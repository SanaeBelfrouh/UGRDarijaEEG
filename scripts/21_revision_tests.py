#!/usr/bin/env python3
"""Etape 21 : deux tests demandes a la relecture (Jose).

    python scripts/21_revision_tests.py --epochs epochs.npz --flags results/essais.csv --out results

1. Lateralisation du mu. La desynchronisation mu de la parole imaginee est-elle
   plus forte a gauche qu'a droite ? Pour chaque essai sans clignement pendant
   la production, le changement de puissance mu (8-13 Hz) est calcule comme a
   l'etape 17 (multitaper, trois segments de 500 ms de 0,4 a 1,9 s contre les
   500 ms avant le go, en dB). Gauche = moyenne de C3, C5, CP1, CP3 ; droite =
   moyenne de C4, C6, CP2, CP4. La difference gauche - droite est testee par
   inversion de signe essai par essai (10 000 permutations, bilateral) ; le
   nombre de sessions dont la moyenne a le meme signe est donne aussi.
   Sortie : ``lateralisation_mu.csv``.

2. Baisse du transfert sans electrodes. Le meilleur transfert articule ->
   imagine (covariance, espace tangent, LDA a retrecissement, recentre, sessions
   laissees de cote) est recalcule sur le montage complet et sur trois montages
   reduits (sans anneau mandibulaire, sans occiput, sans les deux), sur les
   memes essais de test. Chaque montage reduit est compare au complet par
   permutation appariee (05_paired_compare), Holm sur les trois comparaisons.
   Sortie : ``transfert_montages_apparie.csv``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from darija.evaluate import _recenter                                           # noqa: E402
from darija.features import MANUSCRIPT_BANK                                     # noqa: E402
from darija.montages import resolve                                             # noqa: E402
from darija.pipelines import build_representations                              # noqa: E402
from darija.preprocess import common_average_reference, crop                    # noqa: E402
from darija.riemann import covariances                                          # noqa: E402
from darija.stats import balanced_accuracy, holm_bonferroni                     # noqa: E402

LEFT = ("C3", "C5", "CP1", "CP3")
RIGHT = ("C4", "C6", "CP2", "CP4")
TRANSFER_MODEL = "cov_tangent_lda"
TRANSFER_SCHEME = "articule -> imagine, LOSO"
REDUCED = ("sans_machoire_seule", "sans_occipital", "sans_machoire")


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lateralisation(a, flags, n_perm, out):
    erd = load_module("erd", "17_erd_ers.py")
    sf = float(a["sfreq"])
    ch = [str(c) for c in a["ch_names"]]
    lower = [c.lower() for c in ch]
    left = [lower.index(c.lower()) for c in LEFT]
    right = [lower.index(c.lower()) for c in RIGHT]
    rng = np.random.default_rng(0)
    rows = []
    for condition in ("imagined", "articulated"):
        m = np.flatnonzero(a["cond"].astype(str) == condition)
        keys = pd.DataFrame({"session": a["session"][m].astype(str),
                             "trial_index": a["trial_index"][m].astype(int), "pos": m})
        f = flags[flags.cond == condition][["session", "trial_index", "blink_production"]]
        keys = keys.merge(f, on=["session", "trial_index"], how="left")
        keys = keys[~keys.blink_production.fillna(True).astype(bool)]
        X = a["X"][keys.pos.values].astype(np.float64)
        windows = [crop(X, a["times"], *w)[0] for w in (erd.BASELINE, *erd.PRODUCTION)]
        n = min(w.shape[-1] for w in windows)
        mu = {"mu": erd.BANDS["mu"]}
        base = erd.band_power(windows[0][..., :n], sf, mu)
        D = np.mean([10 * np.log10(erd.band_power(w[..., :n], sf, mu) / base)
                     for w in windows[1:]], axis=0)[:, 0]          # (essais, canaux)
        gauche, droite = D[:, left].mean(axis=1), D[:, right].mean(axis=1)
        d = gauche - droite
        obs = d.mean()
        signs = rng.choice((-1.0, 1.0), size=(n_perm, len(d)))
        null = (signs * d).mean(axis=1)
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1)
        ses = keys.session.values
        per_ses = np.array([d[ses == s].mean() for s in np.unique(ses)])
        rows.append(dict(condition=condition, essais=len(d), gauche_db=gauche.mean(),
                         droite_db=droite.mean(), difference_db=obs, p_permutation=p,
                         sessions_meme_signe=int((np.sign(per_ses) == np.sign(obs)).sum()),
                         sessions=len(per_ses)))
        print(f"{condition:11s} gauche {gauche.mean():+.3f} dB, droite {droite.mean():+.3f} dB, "
              f"difference {obs:+.3f} dB, p = {p:.4f}, "
              f"{rows[-1]['sessions_meme_signe']}/{len(per_ses)} sessions de meme signe", flush=True)
    pd.DataFrame(rows).to_csv(out / "lateralisation_mu.csv", index=False)


def transfer_predictions(a, montage, tr):
    """Predictions du meilleur transfert sur un montage, comme 15_transfer."""
    y = a["y"].astype(str)
    ses = a["session"].astype(str)
    cond = a["cond"].astype(str)
    sf = float(a["sfreq"])
    X = a["X"].astype(np.float64)
    if montage != "complet":
        keep = resolve([str(c) for c in a["ch_names"]], montage)
        X = common_average_reference(X[:, keep])
    X, _ = crop(X, a["times"], 0.0, 2.0)
    _, V = np.linalg.eigh(covariances(X[cond == "imagined"]).mean(axis=0))
    X = np.einsum("kc,nct->nkt", V[:, -32:].T, X)
    reps = build_representations(X, sf, bands=MANUSCRIPT_BANK, include=("cov",), n_components=None)
    domain = np.char.add(np.char.add(ses, "|"), cond)
    R = _recenter(reps["cov"], domain)
    return tr.predict(R, y, tr.folds(TRANSFER_SCHEME, ses, cond), TRANSFER_MODEL)


def transfer_montages(a, n_perm, out):
    tr = load_module("tr", "15_transfer.py")
    pc = load_module("pc", "05_paired_compare.py")
    y = a["y"].astype(str)
    ses = a["session"].astype(str)
    preds = {}
    for montage in ("complet", *REDUCED):
        pred, tested = transfer_predictions(a, montage, tr)
        preds[montage] = (pred, tested)
        acc = balanced_accuracy(y[tested], pred[tested], sorted(set(y[tested])))
        print(f"transfert {montage:20s} {100 * acc:6.2f} %", flush=True)
    full, tested = preds["complet"]
    rows = []
    for montage in REDUCED:
        pred, t = preds[montage]
        assert np.array_equal(t, tested), "memes essais de test attendus"
        diff, p, null_mean = pc.paired_permutation(y[tested], pred[tested], full[tested],
                                                   ses[tested], n_perm=n_perm)
        rows.append(dict(montage=montage, reference="complet", modele=TRANSFER_MODEL,
                         schema=TRANSFER_SCHEME, recentre=True,
                         exactitude=balanced_accuracy(y[tested], pred[tested], sorted(set(y[tested]))),
                         exactitude_complet=balanced_accuracy(y[tested], full[tested],
                                                              sorted(set(y[tested]))),
                         difference=diff, p_apparie=p, nulle_moy=null_mean))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm_bonferroni(t.p_apparie.values)
    t.to_csv(out / "transfert_montages_apparie.csv", index=False)
    with pd.option_context("display.width", 200):
        print("\n" + t.round(4).to_string(index=False))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", required=True, help="archive de reference")
    p.add_argument("--flags", required=True, help="essais.csv du script 11")
    p.add_argument("--out", default="results")
    p.add_argument("--n-perm", type=int, default=10000)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a = np.load(args.epochs, allow_pickle=True)
    print("== 1. lateralisation du mu ==", flush=True)
    lateralisation(a, pd.read_csv(args.flags), args.n_perm, out)
    print("\n== 2. baisse du transfert sans electrodes ==", flush=True)
    transfer_montages(a, args.n_perm, out)
    print(f"\nsorties : lateralisation_mu.csv, transfert_montages_apparie.csv dans {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
