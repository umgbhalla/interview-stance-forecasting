# Ben Affleck · court-style trees on TRAIN

The forest had lower pooled log loss than the single tree. P3 remained the lowest-loss path. Adding the two trees left all four one-standard-error decisions unchanged. These are exploratory comparisons on reused TRAIN windows. A confirmatory test would require future interviews. No sealed inputs were used.

| Path | 2011 | 2013 | 2016 | 2019 | Pooled log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| P9 CART | .6150 | .6246 | .4573 | .6756 | .5938 | .2022 | .0660 |
| P10 forest | .5820 | .6143 | .4868 | .6591 | .5850 | .1977 | .0455 |
| Selected policy | .5817 | .6213 | .5203 | .6687 | .5960 | .2028 | .0511 |

The [scoreboard](scores.csv) includes the saved P0–P8 rows and appearance-bootstrap intervals. P5 remains unavailable. P9's pooled 95% interval is [.5286, .6591] and P10's is [.5239, .6467]. These are marginal intervals. They do not test paired superiority.

## Design

The #5307 cohort has 654 eligible stances across 336 questions in 41 appearances. The four expanding windows cover 327 stances, 149 questions and 26 appearances. Each question gets one unit of weight divided equally across its eligible stances. The binary target is negative given an eligible on-target stance. The runner checks P3 log loss against the prior scoreboard in every window and pooled.

The [five P9 trees](trees.md) use host topic parent and leaf, occasion, medium, year and the earlier negative rate for the topic parent. Depth is capped at three. A split must leave at least 20 question units on each side. The full tree first splits on the parent rate at 28.44%. The only other feature it uses is the junket indicator.
The non-monotonic CART splits on `parent_rate` are consistent with topic memorisation because each rate bucket captures a different mix of areas, with filmmaking crafts accounting for 14 of 23 questions in the 24.47–28.44% bucket.

P10 adds earlier overall and leaf rates and an overall rate with a five-year half-life. Rates use one vote per distinct question, adding 0.5 negative and 1.5 total units. Missing or unseen topics fall back to the overall rate. Each feature uses only strictly earlier dates in the fit prefix. Validation answers never update history. One-hot columns come from the fit prefix.

Each forest averages five seeds (0–4), each with 500 bootstrap trees. Inner expanding CV applies the #5307 one-standard-error rule to minimum leaf sizes 10 then 5 stance rows, each with square-root then half-feature sampling. All five fits selected 10 and square root. The [importance ranking](importance.csv) sums mean impurity reductions across each feature's indicators. On full TRAIN the top three were topic parent (21.7%), parent rate (16.4%) and leaf rate (11.6%). Features with more split points can receive greater importance. These percentages measure use in the fitted forest, not causal effects.

As declared before scoring in #5497, the policy considers the P0 floors, P1–P4, P9, P10 and the original P6 stack in order. P7 and P8 remain saved comparisons. The [receipt](receipt.json) records the outer choices of uniform, uniform, TRAIN prior and uniform. Full TRAIN selected uniform.

## Reproduction

Run from the repository root with the synced tabular extra and the original private TRAIN inputs. The output directory must be new.

```sh
python scripts/court-train.py --scale LABEL_SCALE_DIR --folder OCCASION_DIR \
  --topics HOST_TOPIC_DIR/final.json --out runs/court-replay
```
