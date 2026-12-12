# Ben Affleck · TRAIN replay with host topics

The nested policy scored **0.5960** in pooled negative log loss, down from
0.5984. The paired change was −0.0025 (95% episode bootstrap interval
−0.0071 to +0.0021). It selected uniform, uniform, training prior and
uniform in successive windows. The comparison does not establish a gain.

P3 had the lowest observed loss on the original cohort at 0.5771. Its
change from the original P3 was −0.0128 (−0.0334 to +0.0057). Relative
to the updated training prior the difference was −0.0192 (−0.0501 to
+0.0110), and relative to persistence it was −0.0265 (−0.0742 to
+0.0194). No path is promoted. These exploratory intervals are unadjusted
for multiple comparisons.

## Inputs and comparison

The [original scoreboard](../train-v1/README.md) at 861bdc6 reproduced
byte-for-byte. It already had topics for 33 of 149 validation questions.
The new run has 145. The original cohorts, outcome weights, offline BGE
embeddings, occasion features, appearance groups, cutoffs and inner 1-SE
selection stayed fixed. Only the host topic fields changed. W_A and W_B
remain sealed.

All 347 question IDs were coded from host text only. The two coders
agreed on 277 parents (κ 0.7749) and 232 exact codes (κ 0.6564).
The resolver covered all 115 disagreements. Standalone A01 and S02
use their own code as parent. Final versus earlier references agreed on
82 of 94 parents (κ 0.8557) and 72 exact codes (κ 0.7556).
See agreement.csv for the seven batches.

After the original host screen, 336 questions with 654 linked stances
remain. The matched comparison retains each one, using missing topic
for 26 newly coded X or N questions. Four of those are validation
questions. The second comparison removes all 26 from both fits and
their evaluation windows. Each question contributes a total weight of
one. Both comparisons combine media descriptively. Comparability across
media has yet to be established.

## Original cohort · 149 validation questions

W1–W4 start in 2011, 2013, 2016 and 2019. Lower log loss is better.
Change compares the same path with earlier topic features on the same
questions. Intervals resample appearances 1,000 times.

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Change | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.5192 | 0.6475 | 0.5200 | 0.7743 | 0.6036 | 0.5435–0.6662 | +0.0160 | 0.2068 | 0.0543 |
| P0.prior | 0.5801 | 0.6203 | 0.5203 | 0.6777 | 0.5963 | 0.5475–0.6470 | +0.0000 | 0.2029 | 0.0388 |
| P0.uniform | 0.5817 | 0.6213 | 0.5322 | 0.6687 | 0.5984 | 0.5559–0.6434 | +0.0000 | 0.2039 | 0.0549 |
| P1 | 0.5317 | 0.6413 | 0.4610 | 0.8604 | 0.6030 | 0.5107–0.6998 | +0.0155 | 0.2023 | 0.0637 |
| P2 | 0.5836 | 0.6197 | 0.4992 | 0.6844 | 0.5934 | 0.5392–0.6507 | -0.0036 | 0.2017 | 0.0343 |
| P3 | 0.5631 | 0.6171 | 0.4618 | 0.6677 | 0.5771 | 0.5124–0.6380 | -0.0128 | 0.1941 | 0.0684 |
| P4 | 0.5464 | 0.6382 | 0.4830 | 0.6852 | 0.5879 | 0.5245–0.6497 | -0.0002 | 0.1987 | 0.0832 |
| P5 | — | — | — | — | 0/30 shared items | — | — | — | — |
| P6 | 0.5594 | 0.6178 | 0.4708 | 0.6936 | 0.5816 | 0.5187–0.6435 | -0.0098 | 0.1962 | 0.0362 |
| selected | 0.5817 | 0.6213 | 0.5203 | 0.6687 | 0.5960 | 0.5493–0.6456 | -0.0025 | 0.2028 | 0.0511 |

## Screened cohort · 145 validation questions

W1–W4 start in 2011, 2013, 2016 and 2019. Lower log loss is better.
Change compares the same path with earlier topic features on the same
questions. Intervals resample appearances 1,000 times.

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Change | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.5175 | 0.6479 | 0.5200 | 0.7522 | 0.5984 | 0.5394–0.6615 | +0.0160 | 0.2044 | 0.0679 |
| P0.prior | 0.5764 | 0.6194 | 0.5151 | 0.6509 | 0.5894 | 0.5404–0.6420 | +0.0000 | 0.1998 | 0.0477 |
| P0.uniform | 0.5817 | 0.6205 | 0.5322 | 0.6449 | 0.5942 | 0.5528–0.6388 | +0.0000 | 0.2019 | 0.0610 |
| P1 | 0.5422 | 0.6508 | 0.4570 | 0.7778 | 0.5959 | 0.5083–0.6861 | +0.0113 | 0.2002 | 0.0608 |
| P2 | 0.5809 | 0.6228 | 0.4992 | 0.6532 | 0.5889 | 0.5361–0.6448 | -0.0044 | 0.1996 | 0.0295 |
| P3 | 0.5606 | 0.6196 | 0.4631 | 0.6579 | 0.5750 | 0.5079–0.6389 | -0.0127 | 0.1932 | 0.0631 |
| P4 | 0.5457 | 0.6379 | 0.4829 | 0.6702 | 0.5840 | 0.5188–0.6447 | -0.0005 | 0.1968 | 0.0880 |
| P5 | — | — | — | — | 0/30 shared items | — | — | — | — |
| P6 | 0.5507 | 0.6208 | 0.4636 | 0.6659 | 0.5739 | 0.5075–0.6379 | -0.0086 | 0.1929 | 0.0420 |
| selected | 0.5817 | 0.6205 | 0.5322 | 0.6449 | 0.5942 | 0.5528–0.6388 | +0.0000 | 0.2019 | 0.0610 |

## Sensitivity and cold start

The strong-only refit scored 0.5981 on 143 validation questions. On the
same strong subset the original-cohort updated policy scored 0.5959.
Its weak-only result was 0.6501 on just 11 questions. Within publisher
talk, the only stratum reaching eight dates, selection scored 0.6127.

| Prior same-leaf questions | Questions | Selected loss | P3 loss |
|---|---:|---:|---:|
| 0 | 16 | 0.5867 | 0.6199 |
| 1–2 | 24 | 0.6042 | 0.5625 |
| 3–4 | 38 | 0.5820 | 0.5551 |
| 5+ | 67 | 0.5938 | 0.5823 |
| Unknown | 4 | 0.7520 | 0.6160 |

Loss does not decline consistently as topic history grows. No verified retest pairs are available.

## Offline replay

Use the private label-scale folder, host-topic folder and derived folder
containing both frozen occasion files. Install the original baseline inputs
as described in the linked report. Use a new output directory.

```sh
HF_HUB_OFFLINE=1 uv run --offline --locked python scripts/replay-topics.py \
  --scale "$SCALE" --topics "$TOPICS" --folder "$DERIVED" --out runs/topics-repeat
```

The top-level receipt binds topic files and both comparisons to the
original protocol. Each inner manifest describes the shared baseline inputs.
The change tables use episode-paired differences. The paired tables use
persistence as the comparator. Predictions and risk curves regenerate
locally. Per-fold intervals are blank for a single cluster.
