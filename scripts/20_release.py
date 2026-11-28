#!/usr/bin/env python3
"""Etape 20 : le jeu de donnees publie, XDF et copie BIDS.

    python scripts/20_release.py --input <dossier des .xdf> --out <dossier de publication>

Ce que fait le script, session par session :

1. **XDF publie.** Par defaut (``--semitones 0``), le fichier est recopie tel
   qu'il a ete enregistre, voix originale comprise : la participante, premiere
   auteure, a consenti a la publication de sa voix. Avec ``--semitones`` non nul,
   seules les valeurs des echantillons du flux audio sont remplacees, par la meme
   voix decalee d'autant de demi-tons (librosa, McFee et al. 2015) ; en-tetes,
   horodatages, decalages d'horloge, EEG et marqueurs restent alors identiques au
   bit pres, et le fichier garde exactement la meme taille. Dans les deux cas, le
   code de l'article lit les XDF publies comme les originaux.
2. **Copie BIDS** (MNE-BIDS) : l'EEG brut a sa frequence d'origine (1000 ou 500
   Hz), sans filtrage, ni reechantillonnage, ni changement de reference, au format
   BrainVision en float32 ; les marqueurs dans ``events.tsv``, chacun sur
   l'echantillon que le pipeline utilise (le premier dont l'horodatage LSL suit
   celui du marqueur, apres synchronisation des horloges, comme ``load_session``) ;
   l'audio en WAV a cote, avec son decalage par rapport au premier echantillon
   EEG. Les XDF publies sont places dans ``sourcedata/``.
3. **Verification**, sans laquelle rien n'est declare publiable :
   - XDF : meme taille, et tous les octets identiques a l'original hors des valeurs
     des echantillons audio (EEG, marqueurs, horodatages, decalages d'horloge et
     en-tetes compris) ; audio identique a l'original par defaut, effectivement
     modifie avec ``--semitones`` non nul ;
   - BIDS : EEG relu egal a l'XDF a la precision du float32 ; meme nombre
     d'evenements, chacun sur le meme echantillon ;
   - un rapport ``verification.csv`` par session.

Pour tenir en memoire sur 45 min d'audio a 48 kHz, un decalage est applique par
blocs d'environ 60 s, coupes dans un silence et raccordes par un fondu de 10 ms
(voir ``pitch_shift``).

L'audio n'est jamais relu par ``pyxdf`` : sa boucle echantillon par echantillon
prend plus d'une heure par session pour 140 millions d'echantillons a 48 kHz. Les
valeurs et les instants audio sont lus directement dans les blocs du fichier ;
``pyxdf`` ne lit que l'EEG et les marqueurs, avec les options du pipeline.

Nommage BIDS : ``sub-01``, sessions ``01`` a ``08`` (S001 a S008), une seule tache
``darijaspeech`` par session, puisque chaque fichier contient le bloc imagine puis
le bloc articule ; la condition, la phase et le mot sont dans ``trial_type``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from darija.io_xdf import discover_xdf                                          # noqa: E402
from darija.validation import MARKER_STREAM, channel_names, find_streams        # noqa: E402

TASK = "darijaspeech"
SUBJECT = "01"
NUMERIC = {"int8": "<i1", "int16": "<i2", "int32": "<i4", "int64": "<i8",
           "float32": "<f4", "double64": "<f8"}


# --------------------------------------------------------------------------
# lecture brute du format XDF
# --------------------------------------------------------------------------

def _read_varlen(buf: memoryview, pos: int) -> tuple[int, int]:
    width = buf[pos]
    if width not in (1, 4, 8):
        raise ValueError(f"longueur variable invalide ({width}) a l'octet {pos}")
    fmt = {1: "<B", 4: "<I", 8: "<Q"}[width]
    return struct.unpack_from(fmt, buf, pos + 1)[0], pos + 1 + width


def chunks(buf: memoryview):
    """(etiquette, debut du contenu, fin du contenu) de chaque bloc du fichier."""
    if bytes(buf[:4]) != b"XDF:":
        raise ValueError("pas un fichier XDF")
    pos = 4
    while pos < len(buf):
        length, pos = _read_varlen(buf, pos)
        tag = struct.unpack_from("<H", buf, pos)[0]
        yield tag, pos + 2, pos + length
        pos += length


def stream_headers(buf: memoryview) -> dict[int, dict]:
    """Identifiant -> nom, type, nombre de canaux et format, depuis les en-tetes."""
    out = {}
    for tag, start, end in chunks(buf):
        if tag != 2:
            continue
        sid = struct.unpack_from("<I", buf, start)[0]
        xml = bytes(buf[start + 4:end]).decode("utf-8", "replace")

        def field(name, default=""):
            m = re.search(rf"<{name}>(.*?)</{name}>", xml, re.S)
            return m.group(1).strip() if m else default

        out[sid] = dict(name=field("name"), type=field("type"),
                        channel_count=int(field("channel_count", "0")),
                        channel_format=field("channel_format"),
                        nominal_srate=float(field("nominal_srate", "0") or 0))
    return out


def _python_value_runs(buf: np.ndarray, sid: int, value_bytes: int):
    """Version Python de :func:`sample_layout`, bloc par bloc (sans numba).

    Une serie d'echantillons de meme octet d'horodatage a un pas constant : elle
    est lue d'un coup, avec une fenetre d'avance qui double.
    """
    view = memoryview(buf)
    for tag, start, end in chunks(view):
        if tag != 3 or struct.unpack_from("<I", view, start)[0] != sid:
            continue
        n, pos = _read_varlen(view, start + 4)
        offsets = np.empty(n, dtype=np.int64)
        flags = np.zeros(n, dtype=bool)
        i = 0
        while i < n:
            flag = int(buf[pos])
            if flag not in (0, 8):
                raise ValueError(f"octet d'horodatage invalide ({flag}) a l'octet {pos}")
            step = 1 + flag + value_bytes
            # chaque position testee est un vrai debut d'echantillon tant que les
            # precedentes avaient le meme octet : le premier ecart est exact
            run, look = 0, 64
            while i + run < n:
                m = min(look, n - i - run, (end - 1 - pos) // step + 1 - run)
                if m <= 0:
                    break
                bad = np.flatnonzero(buf[pos + step * (run + np.arange(m))] != flag)
                if bad.size:
                    run += int(bad[0])
                    break
                run += m
                look *= 2
            if run == 0:
                raise ValueError(f"bloc d'echantillons mal lu a l'octet {pos}")
            offsets[i:i + run] = pos + 1 + flag + step * np.arange(run)
            flags[i:i + run] = flag == 8
            pos += step * run
            i += run
        if pos != end:
            raise ValueError(f"bloc d'echantillons mal lu (fin {pos} au lieu de {end})")
        yield offsets, flags


try:                                   # parcours compile : quelques secondes par fichier
    from numba import njit
except ImportError:                    # pragma: no cover - repli Python
    njit = None

if njit is not None:
    @njit(cache=False)
    def _varlen(buf, p):
        w = buf[p]
        v = 0
        for b in range(w):
            v |= np.int64(buf[p + 1 + b]) << (8 * b)
        return v, p + 1 + w, w

    @njit(cache=False)
    def _walk(buf, sid, value_bytes, offsets, flags):
        """Parcourt tout le fichier ; remplit offsets/flags si non vides.

        Renvoie le nombre d'echantillons du flux, ou -1 - position en cas d'erreur.
        """
        fill = offsets.shape[0] > 0
        k = 0
        pos = 4
        n_buf = buf.shape[0]
        while pos < n_buf:
            length, p, w = _varlen(buf, pos)
            if w != 1 and w != 4 and w != 8:
                return -1 - pos
            tag = np.int64(buf[p]) | (np.int64(buf[p + 1]) << 8)
            start = p + 2
            end = p + length
            if tag == 3:
                s = (np.int64(buf[start]) | (np.int64(buf[start + 1]) << 8)
                     | (np.int64(buf[start + 2]) << 16) | (np.int64(buf[start + 3]) << 24))
                if s == sid:
                    n, q, w2 = _varlen(buf, start + 4)
                    for _ in range(n):
                        f = buf[q]
                        if f == 8:
                            if fill:
                                offsets[k] = q + 9
                                flags[k] = True
                            q += 9 + value_bytes
                        elif f == 0:
                            if fill:
                                offsets[k] = q + 1
                            q += 1 + value_bytes
                        else:
                            return -1 - q
                        k += 1
                    if q != end:
                        return -1 - q
            pos = end
        return k


def sample_layout(buf: np.ndarray, sid: int, n_ch: int, itemsize: int) -> tuple[np.ndarray, np.ndarray]:
    """Debut des valeurs de chaque echantillon du flux ``sid``, et ses horodatages.

    Chaque echantillon est ``[octet d'horodatage (0 ou 8)][horodatage double si
    8][n_ch valeurs]``. Le parcours est compile (numba) quand c'est possible : son
    cout ne depend alors ni de la taille des blocs ni de la frequence des
    horodatages. Les horodatages absents valent NaN.
    """
    value_bytes = n_ch * itemsize
    if njit is not None:
        buf = np.ascontiguousarray(buf, dtype=np.uint8)
        empty_o, empty_f = np.empty(0, np.int64), np.empty(0, np.bool_)
        n = _walk(buf, sid, value_bytes, empty_o, empty_f)
        if n < 0:
            raise ValueError(f"fichier XDF mal lu a l'octet {-1 - n}")
        offsets, flags = np.empty(n, np.int64), np.zeros(n, np.bool_)
        if _walk(buf, sid, value_bytes, offsets, flags) != n:
            raise ValueError("relecture XDF incoherente")
    else:
        parts = list(_python_value_runs(buf, sid, value_bytes))
        offsets = np.concatenate([o for o, _ in parts]) if parts else np.empty(0, np.int64)
        flags = np.concatenate([f for _, f in parts]) if parts else np.empty(0, bool)
    stamps = np.full(len(offsets), np.nan)
    where = np.flatnonzero(flags)
    for lo in range(0, len(where), 1 << 22):
        sel = where[lo:lo + (1 << 22)]
        raw = buf[(offsets[sel] - 8)[:, None] + np.arange(8)]
        stamps[sel] = np.ascontiguousarray(raw).view("<f8").ravel()
    return offsets, stamps


def audio_value_runs(buf: np.ndarray, sid: int, n_ch: int, itemsize: int):
    """Compatibilite : la disposition entiere, en un seul morceau."""
    yield sample_layout(buf, sid, n_ch, itemsize)


SLICE = 1 << 23                        # echantillons traites a la fois (memoire bornee)


def read_values(buf: np.ndarray, sid: int, n_ch: int, dtype: np.dtype) -> np.ndarray:
    width = n_ch * dtype.itemsize
    offsets, _ = sample_layout(buf, sid, n_ch, dtype.itemsize)
    out = np.empty((len(offsets), n_ch), dtype=dtype)
    for lo in range(0, len(offsets), SLICE):
        o = offsets[lo:lo + SLICE]
        out[lo:lo + len(o)] = buf[o[:, None] + np.arange(width)].reshape(-1).view(dtype).reshape(-1, n_ch)
    return out


def write_values(buf: np.ndarray, sid: int, n_ch: int, values: np.ndarray) -> None:
    width = n_ch * values.dtype.itemsize
    raw = np.ascontiguousarray(values).view(np.uint8).reshape(len(values), width)
    offsets, _ = sample_layout(buf, sid, n_ch, values.dtype.itemsize)
    if len(offsets) != len(values):
        raise ValueError(f"{len(offsets)} echantillons dans le fichier, {len(values)} a ecrire")
    for lo in range(0, len(offsets), SLICE):
        o = offsets[lo:lo + SLICE]
        buf[o[:, None] + np.arange(width)] = raw[lo:lo + len(o)]


def clock_offsets(buf: np.ndarray, sid: int) -> tuple[np.ndarray, np.ndarray]:
    """Mesures de decalage d'horloge (instant, decalage) du flux ``sid``."""
    view = memoryview(buf)
    times, values = [], []
    for tag, start, _ in chunks(view):
        if tag == 4 and struct.unpack_from("<I", view, start)[0] == sid:
            t, o = struct.unpack_from("<dd", view, start + 4)
            times.append(t)
            values.append(o)
    return np.asarray(times), np.asarray(values)


def stream_times(buf: np.ndarray, sid: int, n_ch: int, itemsize: int, srate: float) -> np.ndarray:
    """Instants des echantillons d'un flux regulier, comme ``pyxdf`` les donne.

    Un echantillon sans horodatage suit le precedent de 1/srate ; une droite
    ajustee sur les echantillons horodates retire la gigue (``dejitter``) ; le
    decalage d'horloge, ajuste lineairement, ramene le tout sur l'horloge commune
    (``synchronize_clocks``). Ecart a ``pyxdf`` : une fraction d'echantillon.
    """
    _, known = sample_layout(buf, sid, n_ch, itemsize)
    idx = np.arange(len(known))
    has = ~np.isnan(known)
    if not has.any() or not has[0]:
        raise ValueError("premier echantillon du flux sans horodatage")
    slope, intercept = np.polyfit(idx[has], known[has], 1)
    t = intercept + slope * idx
    ct, co = clock_offsets(buf, sid)
    if len(ct) >= 2:
        b, a = np.polyfit(ct, co, 1)
        t = t + a + b * t
    elif len(ct) == 1:
        t = t + co[0]
    return t


# --------------------------------------------------------------------------
# voix : originale, ou decalee avec --semitones
# --------------------------------------------------------------------------

def quiet_boundaries(x: np.ndarray, sr: float, block_s: float, search_s: float) -> list[int]:
    """Frontieres de blocs placees au moment le plus calme pres de chaque multiple
    de ``block_s`` (trame de 50 ms d'energie minimale a +/- ``search_s``)."""
    n, frame = len(x), int(0.05 * sr)
    bounds = [0]
    for nominal in np.arange(block_s * sr, n - block_s * sr / 2, block_s * sr).astype(int):
        lo, hi = max(bounds[-1] + frame, nominal - int(search_s * sr)), min(n - frame, nominal + int(search_s * sr))
        if hi - lo < frame:
            continue
        seg = x[lo:hi].astype(np.float64)
        m = (hi - lo) // frame
        energy = (seg[:m * frame].reshape(m, frame, -1) ** 2).mean(axis=(1, 2))
        bounds.append(lo + int(np.argmin(energy)) * frame + frame // 2)
    return bounds + [n]


def pitch_shift(x: np.ndarray, sr: float, semitones: float, block_s: float = 60.0,
                search_s: float = 5.0, context_s: float = 0.25, fade_s: float = 0.01) -> np.ndarray:
    """Decale ``x`` (echantillons, canaux) de ``semitones``, meme longueur et type.

    Le decalage d'un seul tenant de 45 min a 48 kHz ne tient pas en memoire. Les
    blocs d'environ ``block_s`` sont donc coupes au moment le plus calme (un
    silence entre deux mots), chacun est decale avec ``context_s`` de contexte de
    chaque cote, puis les blocs sont raccordes par un fondu de ``fade_s``. Un fondu
    long entre deux versions decalees separement creerait des interferences (le
    vocodeur de phase ne garde pas la meme phase d'un bloc a l'autre) ; au milieu
    d'un silence, il n'y a presque rien a raccorder.
    """
    import librosa

    dtype = x.dtype
    scale = float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else 1.0
    n = len(x)
    ctx, fade = int(context_s * sr), max(1, int(fade_s * sr))
    out = np.empty((n, x.shape[1]), dtype=np.float32)
    bounds = quiet_boundaries(x, sr, block_s, search_s)
    tail = None                                    # [debut, debut + fade) selon le bloc precedent
    for start, stop in zip(bounds[:-1], bounds[1:]):
        lo, hi = max(0, start - ctx), min(n, stop + ctx)
        seg = x[lo:hi].astype(np.float32).T / scale
        y = librosa.effects.pitch_shift(seg, sr=sr, n_steps=semitones).T
        body = y[start - lo:stop - lo].copy()
        if tail is not None:
            k = min(len(tail), len(body))
            w = np.linspace(0.0, 1.0, k, endpoint=False, dtype=np.float32)[:, None]
            body[:k] = (1 - w) * tail[:k] + w * body[:k]
        out[start:stop] = body
        tail = y[stop - lo:stop - lo + fade]
    out *= scale
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(dtype)


def release_xdf(src: Path, dst: Path, semitones: float = 0.0) -> dict:
    """Recopie ``src`` dans ``dst`` ; voix decalee si ``semitones`` est non nul.

    Renvoie un resume. Avec ``semitones = 0``, le fichier est copie tel quel.
    """
    buf = np.frombuffer(bytearray(src.read_bytes()), dtype=np.uint8)
    headers = stream_headers(memoryview(buf))
    audio = [(sid, h) for sid, h in headers.items()
             if h["type"].lower() == "audio" or "audio" in h["name"].lower()]
    if len(audio) != 1:
        raise SystemExit(f"{src.name} : {len(audio)} flux audio, 1 attendu")
    sid, h = audio[0]
    if h["channel_format"] not in NUMERIC:
        raise SystemExit(f"{src.name} : format audio {h['channel_format']} non numerique")
    dtype = np.dtype(NUMERIC[h["channel_format"]])
    original = read_values(buf, sid, h["channel_count"], dtype)
    sr = h["nominal_srate"]
    info = dict(audio_stream=h["name"], audio_format=h["channel_format"],
                audio_channels=h["channel_count"], audio_sfreq=sr,
                audio_samples=len(original))
    if semitones == 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return dict(info, audio_values_changed=0.0)
    astamps = stream_times(buf, sid, h["channel_count"], dtype.itemsize, sr)

    import pyxdf
    marker_ids = [k for k, v in headers.items() if v["name"] == MARKER_STREAM]
    if len(marker_ids) != 1:
        raise SystemExit(f"{src.name} : {len(marker_ids)} flux de marqueurs, 1 attendu")
    streams, _ = pyxdf.load_xdf(str(src), select_streams=marker_ids, dejitter_timestamps=True)
    markers = streams[0]
    shifted = pitch_shift(original, sr, semitones)
    write_values(buf, sid, h["channel_count"], shifted)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(buf.tobytes())

    # niveau de la voix avant et apres, dans chaque fenetre de production articulee
    change = []
    for value, t in zip(markers["time_series"], np.asarray(markers["time_stamps"], float)):
        value = str(value[0] if isinstance(value, (list, np.ndarray)) else value)
        if not value.startswith("articulated_start"):
            continue
        i, j = np.searchsorted(astamps, [t, t + 2.0])
        a0 = original[i:j].astype(np.float64)
        a1 = shifted[i:j].astype(np.float64)
        if len(a0) and a0.std() > 0:
            change.append(20 * np.log10(a1.std() / a0.std()))
    change = np.asarray(change)
    q = np.percentile(change, [10, 50, 90]) if len(change) else [np.nan] * 3
    return dict(info, audio_values_changed=float(np.mean(shifted != original)),
                voice_level_change_db_p10=float(q[0]), voice_level_change_db_median=float(q[1]),
                voice_level_change_db_p90=float(q[2]), voice_windows=int(len(change)))


# --------------------------------------------------------------------------
# BIDS
# --------------------------------------------------------------------------

def load_eeg_markers(path: Path, headers: dict[int, dict]):
    """Flux EEG et marqueurs, avec les options du pipeline (``load_session``).

    ``pyxdf`` traite chaque flux independamment (dejitter, horloges) : ne pas lire
    l'audio ne change ni les donnees ni les instants de l'EEG et des marqueurs.
    """
    import pyxdf

    keep = [sid for sid, h in headers.items()
            if not (h["type"].lower() == "audio" or "audio" in h["name"].lower())]
    streams, _ = pyxdf.load_xdf(str(path), select_streams=keep, dejitter_timestamps=True)
    eeg, markers, _ = find_streams(streams)
    return eeg, markers


def marker_samples(eeg_stamps: np.ndarray, marker_stamps: np.ndarray) -> np.ndarray:
    """Echantillon EEG de chaque marqueur : le premier qui ne le precede pas.

    C'est la regle de ``load_session`` (``np.searchsorted(stamps, t)``), donc un
    essai relu depuis ``events.tsv`` commence sur le meme echantillon que dans
    l'article.
    """
    return np.searchsorted(eeg_stamps, marker_stamps).astype(int)


def eeg_sidecar(ses_label: str, sfreq: float) -> dict:
    return {
        "TaskName": TASK,
        "TaskDescription": (
            "Fifteen Moroccan Darija words, shown in Arabizi, imagined (first block, "
            "225 trials) then articulated aloud (second block, 225 trials). Trial: "
            "fixation 1.0-1.5 s, written word 1.0 s, blank 0.8-1.2 s, go cue (three "
            "asterisks) and 2.0 s production window, inter-trial interval 0.5 s."),
        "Instructions": ("Read the word without preparing articulation, remain still "
                         "during the blank screen, and at the go cue speak the word "
                         "aloud or imagine producing it without movement, according "
                         "to the block."),
        "InstitutionName": "University of Granada",
        "InstitutionalDepartmentName": "Brain, Mind and Behavior Research Center (CIMCYC)",
        "Manufacturer": "Brain Products",
        "ManufacturersModelName": "actiCHamp",
        "CapManufacturer": "Brain Products",
        "CapManufacturersModelName": "actiCAP snap, 64 channels",
        "SoftwareVersions": "BrainVision Recorder 1.20.0601; Lab Streaming Layer LabRecorder",
        "EEGPlacementScheme": "extended 10-20",
        "EEGReference": ("FCz is recorded as a data channel; the analyses use the "
                         "common average reference"),
        "EEGGround": "Fpz",
        "PowerLineFrequency": 50,
        "SoftwareFilters": "n/a",
        "RecordingType": "continuous",
        "SamplingFrequency": sfreq,
    }


def write_bids_session(xdf_path: Path, root: Path, ses_label: str, semitones: float = 0.0) -> dict:
    """Ecrit une session en BIDS depuis l'XDF publie ; renvoie les controles."""
    import mne
    from mne_bids import BIDSPath, write_raw_bids, read_raw_bids
    from mne_bids.sidecar_updates import update_sidecar_json
    from scipy.io import wavfile

    buf = np.fromfile(xdf_path, dtype=np.uint8)
    headers = stream_headers(memoryview(buf))
    eeg, markers = load_eeg_markers(xdf_path, headers)
    sfreq = float(eeg["info"]["nominal_srate"][0])
    names = channel_names(eeg)
    data_uv = np.asarray(eeg["time_series"], dtype=np.float32).T
    stamps = np.asarray(eeg["time_stamps"], float)
    values = [str(v[0] if isinstance(v, (list, np.ndarray)) else v)
              for v in markers["time_series"]]
    mstamps = np.asarray(markers["time_stamps"], float)
    samples = marker_samples(stamps, mstamps)
    keep = (samples >= 0) & (samples < data_uv.shape[1])

    info = mne.create_info(names, sfreq, "eeg")
    raw = mne.io.RawArray(data_uv.astype(np.float64) * 1e-6, info, verbose=False)
    raw.set_annotations(mne.Annotations(onset=samples[keep] / sfreq, duration=0.0,
                                        description=np.asarray(values)[keep]))
    raw.info["subject_info"] = {"his_id": f"sub-{SUBJECT}", "sex": 2, "hand": 1}
    raw.info["line_freq"] = 50

    bp = BIDSPath(subject=SUBJECT, session=ses_label, task=TASK, datatype="eeg", root=root)
    write_raw_bids(raw, bp, format="BrainVision", allow_preload=True, overwrite=True, readme=False,
                   verbose=False)
    update_sidecar_json(bp.copy().update(suffix="eeg", extension=".json"),
                        eeg_sidecar(ses_label, sfreq), verbose=False)

    # audio, a cote de l'EEG, avec son decalage dans le temps
    audio = [(sid, h) for sid, h in headers.items()
             if h["type"].lower() == "audio" or "audio" in h["name"].lower()]
    if audio:
        sid, h = audio[0]
        a_sr = h["nominal_srate"]
        dtype = np.dtype(NUMERIC[h["channel_format"]])
        a = read_values(buf, sid, h["channel_count"], dtype)
        a_t0 = float(stream_times(buf, sid, h["channel_count"], dtype.itemsize, a_sr)[0])
        del buf
        beh = root / f"sub-{SUBJECT}" / f"ses-{ses_label}" / "beh"
        beh.mkdir(parents=True, exist_ok=True)
        stem = f"sub-{SUBJECT}_ses-{ses_label}_task-{TASK}_audio"
        wavfile.write(beh / f"{stem}.wav", int(round(a_sr)), a)
        meta = {
            "SamplingFrequency": a_sr,
            "StartTime": a_t0 - float(stamps[0]),
            "StartTimeDescription": "seconds from the first EEG sample (LSL clocks synchronised)",
            "Device": "Audio-Technica AT2020USB-XP, LSL AudioCapture",
        }
        if semitones:
            meta["Anonymisation"] = (f"fixed pitch shift of {semitones:+g} semitones with librosa "
                                     "(McFee et al. 2015); timing kept")
        else:
            meta["VoiceRelease"] = ("original recording, released with the participant's "
                                    "written consent")
        (beh / f"{stem}.json").write_text(json.dumps(meta, indent=2))

    # relecture et controles
    back = read_raw_bids(bp, verbose=False)
    got = back.get_data() * 1e6
    diff = float(np.max(np.abs(got - data_uv))) if got.shape == data_uv.shape else np.inf
    ev = pd.read_csv(bp.copy().update(suffix="events", extension=".tsv").fpath, sep="\t")
    same_samples = (len(ev) == int(keep.sum())
                    and np.array_equal(ev["sample"].to_numpy(int), samples[keep]))
    grid = stamps[0] + np.arange(len(stamps)) / sfreq
    return dict(eeg_channels=len(names), eeg_sfreq=sfreq, eeg_samples=data_uv.shape[1],
                bids_max_abs_diff_uv=diff,
                bids_float32_tolerance_uv=float(np.max(np.abs(data_uv))) * 2 ** -23,
                markers=len(values), events_written=int(len(ev)),
                events_same_samples=bool(same_samples),
                stamps_max_dev_from_grid_samples=float(np.max(np.abs(stamps - grid)) * sfreq))


# --------------------------------------------------------------------------
# verification de l'XDF publie
# --------------------------------------------------------------------------

def compare_xdf(original: Path, released: Path) -> dict:
    """Compare les deux XDF octet par octet.

    Seules les valeurs des echantillons audio peuvent differer : tout autre octet
    (EEG, marqueurs, horodatages, decalages d'horloge, en-tetes) doit etre
    identique, ce qui garantit que tout lecteur d'XDF relit les memes EEG,
    marqueurs et instants que dans l'original.
    """
    a = np.fromfile(original, dtype=np.uint8)
    b = np.fromfile(released, dtype=np.uint8)
    if len(a) != len(b):
        return dict(xdf_same_size=False, xdf_identical_outside_audio_values=False,
                    xdf_audio_changed=False)
    mask = np.zeros(len(a), dtype=bool)
    for sid, h in stream_headers(memoryview(a)).items():
        if not (h["type"].lower() == "audio" or "audio" in h["name"].lower()):
            continue
        width = h["channel_count"] * np.dtype(NUMERIC[h["channel_format"]]).itemsize
        offsets, _ = sample_layout(a, sid, h["channel_count"], width // h["channel_count"])
        for lo in range(0, len(offsets), SLICE):
            mask[(offsets[lo:lo + SLICE, None] + np.arange(width)).ravel()] = True
    diff = a != b
    return dict(xdf_same_size=True,
                xdf_identical_outside_audio_values=not bool(np.any(diff & ~mask)),
                xdf_audio_changed=bool(np.any(diff & mask)))


def dataset_files(root: Path, semitones: float, license_: str) -> None:
    from mne_bids import make_dataset_description

    make_dataset_description(
        path=root, overwrite=True, dataset_type="raw", data_license=license_,
        name="DarijaEEG: imagined and articulated speech in Moroccan Darija",
        authors=["Sanae Belfrouh", "Fatima Zahra Salmam", "Rahhal Errattahi",
                 "Owais Mujtaba Khanday", "Mohamed Baha Ben Ticha", "Marc Ouellet",
                 "Jose A. Gonzalez-Lopez"],
        funding=["PID2022-141378OB-C22 and AIA2025-163317-C32, "
                 "MICIU/AEI/10.13039/501100011033 and ERDF/EU"],
        ethics_approvals=["Ethics Committee for Human Research, University of Granada, "
                          "4210/CEIH/2024"],
        references_and_links=["https://github.com/SanaeBelfrouh/UGRDarijaEEG"],
        verbose=False)
    (root / ".bidsignore").write_text("*_audio.wav\n*_audio.json\nverification.csv\n")
    (root / "README").write_text(
        "DarijaEEG\n=========\n\n"
        "One native speaker of Moroccan Darija, eight sessions on separate days, fifteen "
        "words imagined then articulated (225 trials each per session), 64-channel EEG "
        "(Brain Products actiCHamp), audio at 48 kHz and event markers, synchronised with "
        "the Lab Streaming Layer.\n\n"
        "- sub-01/ses-XX/eeg: raw EEG at the recorded rate (1000 Hz; 500 Hz in ses-06 and "
        "ses-07), BrainVision float32, no filtering; events.tsv holds every protocol "
        "marker (trial_type = condition_phase[:word]).\n"
        + (("- sub-01/ses-XX/beh: audio of the session, WAV, voice anonymised by a fixed "
            f"pitch shift of {semitones:+g} semitones (librosa); StartTime in the JSON gives "
            "its offset from the first EEG sample.\n"
            "- sourcedata/xdf: the eight XDF files as recorded, with only the audio samples "
            "replaced by the shifted voice; EEG, markers, timestamps and clock offsets are "
            "unchanged byte for byte. The analysis code reads these files directly.\n\n")
           if semitones else
           ("- sub-01/ses-XX/beh: audio of the session, WAV, original voice (released with "
            "the participant's written consent); StartTime in the JSON gives its offset "
            "from the first EEG sample.\n"
            "- sourcedata/xdf: the eight XDF files as recorded, unchanged. The analysis code "
            "reads these files directly.\n\n")) +
        "Code: https://github.com/SanaeBelfrouh/UGRDarijaEEG (scripts/20_release.py "
        "produced this folder and its verification.csv).\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="dossier des XDF originaux")
    p.add_argument("--out", required=True, help="dossier de publication (racine BIDS)")
    p.add_argument("--semitones", type=float, default=0.0,
                   help="decalage de la voix en demi-tons (defaut 0 : voix originale ; "
                        "vers l'aigu si positif)")
    p.add_argument("--license", default="CC-BY-4.0")
    p.add_argument("--sessions", nargs="*", default=None, help="S001 ... (defaut : toutes)")
    args = p.parse_args()
    missing = []
    needed = [("mne_bids", "mne-bids"), ("pybv", "pybv>=0.7.3")]
    if args.semitones:
        needed.append(("librosa", "librosa"))
    for module, package in needed:
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        raise SystemExit("dependances de publication manquantes : pip install " + " ".join(missing))
    root = Path(args.out)
    if root.resolve() == Path(args.input).resolve():
        raise SystemExit("--out doit differer de --input : les originaux ne sont jamais modifies")
    root.mkdir(parents=True, exist_ok=True)

    sessions = discover_xdf(args.input)
    if args.sessions:
        sessions = {k: v for k, v in sessions.items() if k in args.sessions}
    if not sessions:
        raise SystemExit(f"aucun XDF sous {args.input}")
    dataset_files(root, args.semitones, args.license)

    rows = []
    for ses, src in sorted(sessions.items()):
        label = f"{int(re.sub(r'\D', '', ses) or 0):02d}"
        t0 = time.time()
        dst = root / "sourcedata" / "xdf" / f"sub-{SUBJECT}_ses-{label}_task-{TASK}.xdf"
        row = dict(session=ses, bids_session=label, source=src.name)

        def step(what: str) -> None:
            print(f"  {ses} [{time.time() - t0:6.0f} s] {what}", flush=True)

        step("decalage de la voix" if args.semitones else "copie de l'XDF")
        row.update(release_xdf(src, dst, args.semitones))
        step("comparaison octet par octet avec l'original")
        row.update(compare_xdf(src, dst))
        step("copie BIDS et relecture")
        row.update(write_bids_session(dst, root, label, args.semitones))
        row["seconds"] = round(time.time() - t0, 1)
        ok = (row["xdf_same_size"] and row["xdf_identical_outside_audio_values"]
              and row["xdf_audio_changed"] == bool(args.semitones) and row["events_same_samples"]
              and row["bids_max_abs_diff_uv"] <= row["bids_float32_tolerance_uv"])
        row["verifie"] = bool(ok)
        rows.append(row)
        # rapport reecrit apres chaque session : un arret en cours de route garde
        # la trace des sessions deja verifiees
        pd.DataFrame(rows).to_csv(root / "verification.csv", index=False)
        voice = (f"{100 * row['audio_values_changed']:.1f} % modifies, niveau de la voix "
                 f"{row['voice_level_change_db_median']:+.1f} dB en mediane"
                 if args.semitones else "voix originale")
        print(f"{ses} -> ses-{label} : EEG {row['eeg_channels']} canaux a {row['eeg_sfreq']:g} Hz, "
              f"{row['markers']} marqueurs, audio {row['audio_samples']} echantillons "
              f"({voice}) ; ecart BIDS max "
              f"{row['bids_max_abs_diff_uv']:.2e} uV ; {'VERIFIE' if ok else 'ECHEC'} "
              f"({row['seconds']:.0f} s)", flush=True)

    report = pd.DataFrame(rows)
    report.to_csv(root / "verification.csv", index=False)
    bad = report[~report.verifie]
    print(f"\n{len(report) - len(bad)} / {len(report)} sessions verifiees ; rapport : "
          f"{root / 'verification.csv'}")
    if len(bad):
        print("ECHEC pour : " + ", ".join(bad.session) + " — ne pas publier ce dossier")
        return 1
    print("Avant depot : faire passer le validateur BIDS (https://bids-standard.github.io/"
          "bids-validator/) sur ce dossier.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
