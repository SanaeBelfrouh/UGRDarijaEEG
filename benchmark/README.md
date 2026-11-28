# DarijaEEG benchmark partitions

`partitions.csv` fixes the two partitions of the benchmark, so that results
obtained by other groups are computed on the same folds. The partitions are the
same for imagined and articulated speech.

Each row is one recording sub-block of one condition in one session:

| column | meaning |
|---|---|
| `session` | recording session, S001 to S008 |
| `sub_block` | recording sub-block within the block (0 to 7); a break follows every 30 trials |
| `first_trial`, `last_trial`, `n_trials` | positions of the sub-block in the block of 225 trials, in presentation order |
| `loso_fold` | fold of the leave-one-session-out partition (one fold per session) |
| `subblock_fold` | fold of the sub-block partition: the 64 sub-blocks of a condition, in recording order, split into five folds of 12 or 13 consecutive sub-blocks |

A trial belongs to the fold of its sub-block. The trial position in the block is
the order of presentation, as rebuilt from the marker stream
(`trial_index` in the archives written by `scripts/01_build_epochs.py`, sub-block
from the `break_start` markers). The file is generated from `src/darija/cv.py`,
the code used for every result of the paper.
