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

## Verified stance sensitivity (#5193)

Add `--v1` to the synthetic replay to generate two cohorts per fold and
pooled. The primary estimand is the probability of a negative sign given an
accepted on-target stance. It does not estimate whether Ben Affleck takes a
stance. Missed stances and verifier selection can change the mix of signs.

`decode_predict.rolling.evaluate_v1` takes the existing TRAIN frame with one
unique source_id per retained stance and an additional confidence column.
The upstream merge owns vote validation, adjudication and the original
turn-to-stance mapping. Retain a majority sign and classify unanimous
presence as strong and two affirmative votes as weak. Exclude rejected,
off-target and unresolved labels before assigning one total weight per
question. Never replace absent signs with zero.

Both cohorts share one fit and one selection per prefix. The weak-only
diagnostic keeps the original forecasts and divides each question's unit
weight among its weak labels. It cannot enter selection. Empty subsets
have a reason and no score. Fresh validation may run in parallel. Supply
its sign agreement as a proportion once measured. Values below 0.90 stop
the run. Pending validation is explicitly marked. Presence kappa, sign
alpha and per-class precision and recall remain separate label diagnostics.

The six-window fixture gives 56 primary and 28 weak answers per active path.
Changing every confidence tag to strong leaves forecasts and decisions
unchanged. These are synthetic controls only.

## Fresh-50 validation before panel adjudication

On 50 TRAIN passages, the verifiers retained 122 of 127 proposals, 118
strong and four weak. On matched stances, signs agreed with independent
Opus on 94/97 and Sonnet on 65/68. Both clear the 0.90 stop rule.
These denominators differ. Sign agreement conditional on a match cannot
measure missed stances or establish accuracy on all proposed claims.

For binary presence of any stance in a passage, the two independent coders
agreed on 47/50. Both found stances on 39 passages and neither on eight.
Opus alone found two and Sonnet alone found one. Cohen's kappa was 0.805.
Verifier consensus compared with Opus gave 0.864 and with Sonnet 0.805.
These are pairwise agreements. The adjudicated reference is pending.
The earlier estimate near 0.60 came from a different assessment.

Run `python scripts/fresh-presence.py "$FRESH_DIR"` on the frozen private
inputs to reproduce fresh-presence.json. For the panel comparison append
`--panel "$FRESH_DIR/adjudicate_panel.csv"`. Every blinded union item
requires one resolved presence decision. A single affirmative item makes
its passage positive. Include all 50 passages, even those without proposals.
The panel can judge only proposals in the union. Shared omissions remain
unobservable. The output contains aggregate counts and file digests only.
