# Ben Affleck label engines

**No engine qualifies for scale.** All data here come from TRAIN. TEST means the second 50 passages of the [frozen Gold100 split](turn-dev.md). No temporal evaluation data were read. The owner accepted the [adjudicated DEV reference](combo-dev.md) subject to later individual overrides. No human agreement rate was measured.

| Engine | Evaluation | Negative precision | Negative recall | Positive precision | Positive recall |
|---|---|---:|---:|---:|---:|
| Independent Opus agent c | Adjudicated DEV, in turn | 17/18 | 17/20 | 15/17 | 15/17 |
| Independent Opus agent c | Original TEST, in turn | 8/12 | 8/9 | 6/14 | 6/8 |
| Independent Opus agent c | Original TEST, full | 8/12 | 8/14 | 6/14 | 6/13 |
| [Batched Opus API d-prime](batch-dev.md) | Adjudicated DEV, in turn | 8/10 | 8/20 | 8/11 | 8/17 |
| Independent Astra coder f | Adjudicated DEV, in turn | 17/20 | 17/20 | 15/21 | 15/17 |
| Independent Astra coder f | Adjudicated DEV, full | 17/20 | 17/21 | 15/21 | 15/19 |

The declared gate requires 90% negative precision, 85% positive precision and 70% recall for both. Neutral is descriptive. Only c qualified for the one-time TEST. The TEST reference is the original proxy. DEV adjudication explicitly reconsidered unmatched c outputs and sign differences, so its reference is more favorable to c. Differences between these scores cannot be attributed solely to generalization.

## Sign matrices

Each cell is a row with predicted negative, neutral, positive and missed counts. Unmatched outputs enter the precision denominators. A reference outside its answer turn counts as a miss only in the full scope.

| Engine and scope | Gold negative | Gold neutral | Gold positive | Unmatched outputs |
|---|---|---|---|---|
| c TEST in turn | 8 0 0 1 | 0 1 0 0 | 0 1 6 1 | 4 2 8 0 |
| c TEST full | 8 0 0 6 | 0 1 0 0 | 0 1 6 6 | 4 2 8 0 |
| f DEV in turn | 17 0 0 3 | 0 1 0 0 | 0 0 15 2 | 3 1 6 0 |
| f DEV full | 17 0 0 4 | 0 1 0 0 | 0 0 15 4 | 3 1 6 0 |

The Opus agent returned 30 predictions across 26 of 50 passages. Of 28 reference stances, ten had evidence outside the supplied turn. As on DEV, align by target and evaluative dimension with overlapping evidence, one to one. Count context-resolved judgments in this sign evaluation, including two generic targets tagged N02 whose claims and quotes identify the host's item. The original reference contains X02, so retain X02 predictions. The self-mocking monologue claim had disjoint quotes and contributes an extra output and a miss. Of 16 matched stances, 15 had the reference sign. Fourteen unmatched predictions explain most of the precision loss.

An existing Astra session without access to grades coded DEV independently. All 33 matched stances had the reference sign, but ten unmatched outputs reduce precision. Neither f nor d-prime received TEST. Neither matched-only agreement nor agent-versus-proxy agreement supplies the [cross-engine alpha](label-scale.md) required for scale.

[Opus TEST scores](../reports/turn-test.json) and [Astra DEV scores](../reports/astra-dev.json) contain no transcript text. The fixed-file scoring modules turn_test_score and astra_dev_score pin the private candidate hashes and reviewed alignment indices. Keep the TEST result fixed. No further prompt selection on these passages.
