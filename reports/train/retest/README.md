# Cross-year consistency of Ben Affleck's answers

**A retest ceiling remains unidentified.** Across 959 pairs with the same host topic leaf and invitation, estimated three-way sign agreement was **63.2%** (appearance-bootstrap 95% interval 54.6–71.4%). Pair endpoints had an imbalanced sign mix. Two independent draws from that mix would agree 62.8% of the time. Chance-corrected agreement was 0.013.

| TRAIN comparison | Pairs | Questions | Three-way agreement [95% interval] | Chance | Negative vs other agreement |
|---|---:|---:|---:|---:|---:|
| All qualifying pairs | 959 | 217 | 63.2% [54.6–71.4%] | 62.8% | 67.5% |
| Both questions have a single consistent sign | 513 | 148 | 72.3% [58.4–83.9%] | 72.8% | 75.4% |
| Remove largest category | 548 | 186 | 59.6% [50.2–69.6%] | 58.6% | 64.9% |

The original TRAIN membership retained 336 questions. Excluding 26 X/N codes and 21 broad parents with children left 289. Pair every two distinct questions from different calendar years and different appearances within an exact leaf and invitation. A standalone root without children counts as a leaf. This gave 33 groups, 25 leaves, 36 participating appearances and 206 distinct appearance pairs. The neutral-invitation E04.1 group accounts for 411 pairs. One question appears in 30 pairs. The independently enumerated sorted pair file and our construction give SHA256 `86c80c667fd888ef0a0b5a295cc533ca838365158ca3c748682739d458c64baf`.

For each question use its distribution over negative, neutral and positive eligible stances. For each pair take the dot product of the two distributions, the match probability for independently sampled stances. Average equally over pairs. For chance agreement use the sum of squared pooled endpoint frequencies, counting each endpoint once per pair. Kappa is (agreement − chance) / (1 − chance). Resample whole appearances 1,000 times with seed 0 and weight a pair by the product of its endpoint appearance multiplicities. Report the 2.5th and 97.5th percentiles. All 1,000 draws had support for each comparison.

Different targets, situations and years can change the answer within one category. No human-verified same-claim mapping exists here. Dividing a model score by this agreement would misstate reliability. The comparison measures consistency under a coarse question grouping and cannot bound predictive accuracy.

Reproduce [results.json](results.json) using `python -m decode_predict.repeat_agreement PUBLIC_V2_FOLDER`. Only TRAIN label, occasion and framing CSVs are read from the dataset.
