> **Retired TRAIN experiment · split 4530.** Sonnet predictions entered the historical comparison and hybrid features. Keep llm, llm-prior and hybrid-tree as references only. This archive cannot be used for model selection.

# Ben Affleck · train-only macro-F1

Publisher labels are the primary track. The second track adds caption excerpts.
Each track uses its own dates and validation rows. The difference between tracks cannot isolate the effect of captions.
The human audit was pending at run time. No held-out text entered evaluation.

![Paired differences](deltas.png)

| Twin | Publisher macro-F1 | Δ vs majority [95% CI] | With captions macro-F1 | Δ vs majority [95% CI] |
|---|---:|---:|---:|---:|
| tree | 0.221 | 0.073 [0.027, 0.129] | 0.189 | 0.038 [0.003, 0.077] |
| hybrid-tree | 0.221 | 0.073 [0.027, 0.129] | 0.189 | 0.038 [0.003, 0.077] |
| llm-prior | 0.221 | 0.073 [0.036, 0.116] | 0.229 | 0.077 [0.038, 0.125] |
| random-forest | 0.220 | 0.072 [0.024, 0.130] | 0.199 | 0.048 [0.010, 0.089] |
| llm | 0.218 | 0.070 [0.032, 0.112] | 0.193 | 0.041 [0.006, 0.082] |
| content | 0.214 | 0.065 [0.013, 0.121] | 0.194 | 0.042 [-0.010, 0.098] |
| dynamic | 0.209 | 0.061 [0.025, 0.100] | 0.191 | 0.039 [0.004, 0.080] |
| last-stance | 0.183 | 0.035 [-0.002, 0.072] | 0.185 | 0.034 [-0.020, 0.072] |
| rulefit | 0.157 | 0.008 [-0.032, 0.054] | 0.164 | 0.013 [-0.033, 0.059] |
| majority | 0.148 | 0.000 [0.000, 0.000] | 0.151 | 0.000 [0.000, 0.000] |
| corels | 0.148 | 0.000 [0.000, 0.000] | 0.151 | 0.000 [0.000, 0.000] |
| gosdt | 0.148 | 0.000 [0.000, 0.000] | 0.151 | 0.000 [0.000, 0.000] |
| tabpfn | 0.148 | 0.000 [0.000, 0.000] | 0.151 | 0.000 [0.000, 0.000] |
| fft | 0.135 | -0.013 [-0.061, 0.033] | 0.097 | -0.054 [-0.103, -0.008] |

Majority is refitted on each prefix. Each interval uses 1,000 paired question resamples of pooled validation predictions. Each draw subtracts the majority score on the same sampled rows. Repeated episodes can narrow these intervals.

## Data quality and stance distribution

| Track | Rows | N | −2 | −1 | 0 | +1 | +2 |
|---|---|---:|---:|---:|---:|---:|---:|
| publisher | train | 294 | 4 (1.4%) | 77 (26.2%) | 12 (4.1%) | 168 (57.1%) | 33 (11.2%) |
| publisher | validation | 156 | 2 (1.3%) | 42 (26.9%) | 7 (4.5%) | 92 (59.0%) | 13 (8.3%) |
| inclusive | train | 351 | 4 (1.1%) | 83 (23.6%) | 13 (3.7%) | 210 (59.8%) | 41 (11.7%) |
| inclusive | validation | 138 | 2 (1.4%) | 32 (23.2%) | 5 (3.6%) | 84 (60.9%) | 15 (10.9%) |

[Publisher diagnostics](publisher/README.md) · [Full scores and accuracy deltas](publisher/scorecard.md) · [Per-topic accuracy](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/publisher/topics.csv) · [Abstention reasons](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/publisher/abstentions.csv)

[Inclusive diagnostics](inclusive/README.md) · [Full scores and accuracy deltas](inclusive/scorecard.md) · [Per-topic accuracy](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/inclusive/topics.csv) · [Abstention reasons](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/inclusive/abstentions.csv)
