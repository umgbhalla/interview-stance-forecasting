# Ben Affleck rolling origins · provisional C7/C9/C11 amendment

The two previous evaluation cohorts overlap. All 10 original #4530 held-out
IDs occur among the 31 freeze-01 v2 candidates. Their dates interleave.
The proposed calendar windows preserve time order and count each answer
once. The original cohort remains a subset for separate reporting. The
terminal split proposal awaits confirmation. Both terminal windows are sealed.

| Origin inclusive | Prefix candidates | Next window | Original held-out subset |
|---|---:|---:|---:|
| 2011-01-01 | 55 | 15 | 0 |
| 2013-01-01 | 70 | 54 | 0 |
| 2016-01-01 | 124 | 19 | 0 |
| 2019-01-01 | 143 | 25 | 0 |
| 2025-04-17 | 168 | 8 | 3 |
| 2026-01-01 | 176 | 23 | 7 |

These are registry counts before deduplication, screening and labelling.
The initial 55 candidates supply history. Every subsequent window ends
just before the next cutoff. No registered tour crosses a cutoff.
Recheck the schedule on any new registry revision. The final prefix of
176 is a prospective count only. No terminal outcomes have been read.

## Synthetic verification

Run from the repository root with the pinned registry and original split
metadata. The CLI reads zero real labels or transcripts. It needs P3 and P4
from main 200498c. Use an empty, new directory for replay.

```sh
uv run --offline --locked python scripts/rolling.py --registry "$REGISTRY" \
  --original data/derived/ben-affleck/splits.json --out runs/paths/origins
```

The synthetic fixture uses all six windows. Nine policies each forecast
56 answers across 42 questions in 14 episodes. The synthetic scoreboard
includes each fold and a pooled row. It recomputes metrics on concatenated
outer predictions with unit total weight per question. Confidence intervals
resample episodes and tours independently. Empty windows and prefixes
shorter than five dates retain their index with a reason. At least eight
dates are required in each attribution and medium stratum.

The inner three-window selection and path settings remain as registered in
#5120. Each refit uses every earlier eligible episode in its stratum.
Outer forecasts never tune their own model. P5 requires 30 verified shared
items. See the parent README for metric definitions. The script regenerates
predictions, cold-start and risk-coverage curves alongside the scoreboard.
The earlier three-window receipt remains reproducible at 9c9d1af.
