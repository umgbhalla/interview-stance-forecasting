# Ben Affleck · C9 host-question ladder

**Training episodes only, frozen comparison #4756.** Each question contributes one unit of weight across its stance labels. No held-out episodes were scored. The human audit and source review were pending at the time of this run.

The registered procedure chose B6 drift in all three folds on both tracks. B3 question retrieval had lower negative-sign log loss than drift on the publisher track (0.438 versus 0.537). The inclusive interval for that difference crossed zero. These exploratory comparisons did not change selection. B2 had no eligible policy questions and B0 had no verified survey links. The B0 training prior coincided with the B1 long-run mean.

[Reviewed policy coverage](policy-coverage.md) · [Publisher results](#publisher-labels-primary) · [Inclusive results](#with-caption-excerpts-sensitivity) · [Ladder definitions and replay](../../docs/host-ladder.md)

The [replay script](../../scripts/host-ladder.py) produced these results at `e939bd9`. File names below are relative to each track in the replay output. See the [private tables at HF revision 787b174f](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/tree/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-dyn/floor36) and [archive checksums](derived-sha256.txt).

Provisional labels. The frozen selection is unchanged. B2 uses dated Democratic platforms for Ben Affleck and abstains outside matched policies. Paired 95% intervals resample whole episodes 1,000 times. See [evaluation methods](../../docs/host-eval.md).

## Publisher labels (primary)

45 validation questions across 6 episodes yielded 85 stance labels.

Question-weighted shares were 20.8% negative, 5.6% balanced and 73.6% positive.
Inner selection chose fold 1 drift, fold 2 drift, fold 3 drift.

| Model | P(negative) log loss | Δ vs drift [95% CI] | Brier | Brier skill | Sign macro-F1 | Balanced accuracy | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 · chance | 0.550 | +0.013 [-0.034, +0.037] | 0.180 | -0.032 | 0.236 | 0.212 | 1.000 |
| B3 · content | 0.438 | -0.099 [-0.188, -0.051] | 0.139 | 0.205 | 0.393 | 0.394 | 1.000 |
| B4 · corels | 0.539 | +0.002 [-0.017, +0.033] | 0.177 | -0.012 | 0.278 | 0.323 | 1.000 |
| B6 · drift | 0.537 | +0.000 [+0.000, +0.000] | 0.175 | 0.000 | 0.283 | 0.333 | 1.000 |
| B4 · fft | 0.535 | -0.002 [-0.074, +0.094] | 0.171 | 0.024 | 0.283 | 0.333 | 1.000 |
| B5 · gbt | 0.942 | +0.405 [+0.273, +0.539] | 0.261 | -0.495 | 0.444 | 0.446 | 1.000 |
| B4 · gosdt | 0.519 | -0.018 [-0.045, +0.018] | 0.167 | 0.043 | 0.283 | 0.333 | 1.000 |
| B6 prototype · hierarchical | 0.590 | +0.053 [-0.064, +0.156] | 0.203 | -0.163 | 0.259 | 0.261 | 1.000 |
| B1 · last-stance | 0.829 | +0.292 [+0.040, +0.656] | 0.200 | -0.143 | 0.385 | 0.390 | 1.000 |
| Primary · logistic | 0.513 | -0.024 [-0.056, +0.002] | 0.166 | 0.052 | 0.105 | 0.298 | 0.978 |
| B1 · long-run-mean | 0.518 | -0.019 [-0.046, +0.019] | 0.167 | 0.043 | 0.283 | 0.333 | 1.000 |
| B5 · random-forest | 0.536 | -0.001 [-0.036, +0.060] | 0.179 | -0.022 | 0.280 | 0.327 | 1.000 |
| Primary · ridge | 0.638 | +0.101 [-0.023, +0.257] | 0.178 | -0.019 | 0.283 | 0.333 | 1.000 |
| B4 · rulefit | 0.756 | +0.219 [+0.092, +0.314] | 0.247 | -0.413 | 0.265 | 0.296 | 1.000 |
| B6 · selected | 0.537 | +0.000 [+0.000, +0.000] | 0.175 | 0.000 | 0.283 | 0.333 | 1.000 |
| B5 · tabpfn | 0.526 | -0.011 [-0.035, +0.019] | 0.170 | 0.028 | 0.283 | 0.333 | 1.000 |
| B0 · train-prior | 0.518 | -0.019 [-0.046, +0.019] | 0.167 | 0.043 | 0.283 | 0.333 | 1.000 |

### Decisions per distinct question

| Model | Negative | Balanced | Positive | Abstained |
|---|---:|---:|---:|---:|
| B0 · chance | 11 | 11 | 23 | 0 |
| B3 · content | 3 | 0 | 42 | 0 |
| B4 · corels | 1 | 0 | 44 | 0 |
| B6 · drift | 0 | 0 | 45 | 0 |
| B4 · fft | 0 | 0 | 45 | 0 |
| B5 · gbt | 13 | 2 | 30 | 0 |
| B4 · gosdt | 0 | 0 | 45 | 0 |
| B6 prototype · hierarchical | 15 | 0 | 30 | 0 |
| B1 · last-stance | 6 | 0 | 39 | 0 |
| Primary · logistic | 44 | 0 | 0 | 1 |
| B1 · long-run-mean | 0 | 0 | 45 | 0 |
| B5 · random-forest | 1 | 0 | 44 | 0 |
| Primary · ridge | 0 | 0 | 45 | 0 |
| B4 · rulefit | 4 | 0 | 41 | 0 |
| B6 · selected | 0 | 0 | 45 | 0 |
| B5 · tabpfn | 0 | 0 | 45 | 0 |
| B0 · train-prior | 0 | 0 | 45 | 0 |

Matched 80% coverage (`matched-coverage.csv`) is descriptive only. Outer confidence ranks do not determine fitted cutoffs.

### Episode sensitivity

- B0 · chance minus B6 drift ranged from +0.004 to +0.030 after omitting one validation episode at a time.
- B3 · content minus B6 drift ranged from -0.119 to -0.068 after omitting one validation episode at a time.
- B4 · corels minus B6 drift ranged from -0.006 to +0.010 after omitting one validation episode at a time.
- B4 · fft minus B6 drift ranged from -0.025 to +0.037 after omitting one validation episode at a time.
- B5 · gbt minus B6 drift ranged from +0.353 to +0.445 after omitting one validation episode at a time.
- B4 · gosdt minus B6 drift ranged from -0.026 to -0.002 after omitting one validation episode at a time.
- B6 prototype · hierarchical minus B6 drift ranged from -0.000 to +0.087 after omitting one validation episode at a time.
- B1 · last-stance minus B6 drift ranged from +0.189 to +0.381 after omitting one validation episode at a time.
- Primary · logistic minus B6 drift ranged from -0.033 to -0.002 after omitting one validation episode at a time.
- B1 · long-run-mean minus B6 drift ranged from -0.027 to -0.001 after omitting one validation episode at a time.
- B5 · random-forest minus B6 drift ranged from -0.019 to +0.013 after omitting one validation episode at a time.
- Primary · ridge minus B6 drift ranged from +0.070 to +0.179 after omitting one validation episode at a time.
- B4 · rulefit minus B6 drift ranged from +0.194 to +0.267 after omitting one validation episode at a time.
- B6 · selected minus B6 drift ranged from +0.000 to +0.000 after omitting one validation episode at a time.
- B5 · tabpfn minus B6 drift ranged from -0.016 to +0.003 after omitting one validation episode at a time.
- B0 · train-prior minus B6 drift ranged from -0.027 to -0.001 after omitting one validation episode at a time.

### Secondary five-class results

| Model | Five-class macro-F1 | Quadratic weighted κ | MAE |
|---|---:|---:|---:|
| B0 · chance | 0.102 | -0.090 | 1.299 |
| B3 · content | 0.262 | 0.306 | 0.582 |
| B4 · corels | 0.151 | -0.031 | 0.627 |
| B6 · drift | 0.154 | 0.000 | 0.582 |
| B4 · fft | 0.154 | 0.000 | 0.582 |
| B5 · gbt | 0.257 | 0.144 | 0.764 |
| B4 · gosdt | 0.154 | 0.000 | 0.582 |
| B6 prototype · hierarchical | 0.146 | -0.134 | 0.981 |
| B1 · last-stance | 0.214 | 0.210 | 0.612 |
| Primary · logistic | 0.069 | -0.000 | 1.637 |
| B1 · long-run-mean | 0.154 | 0.000 | 0.582 |
| B5 · random-forest | 0.152 | -0.002 | 0.612 |
| Primary · ridge | 0.154 | 0.000 | 0.582 |
| B4 · rulefit | 0.150 | -0.190 | 0.745 |
| B6 · selected | 0.154 | 0.000 | 0.582 |
| B5 · tabpfn | 0.154 | 0.000 | 0.582 |
| B0 · train-prior | 0.154 | 0.000 | 0.582 |

All metrics and paired intervals (`scores.csv`) · Omitted episodes (`loo.csv`) · Fold selection (`selection.csv`) · Predictions (`predictions.csv`) · Earlier neighbours (`neighbors.csv`)

### Outer procedure estimates by episode

Model | Log loss [95% CI] | Brier [95% CI] | AURC | Coverage | Risk at target
---|---:|---:|---:|---:|---:
B0 · chance | 0.550 [0.488, 0.653] | 0.180 [0.151, 0.230] | 0.559 | 80.0% | 0.613
B3 · content | 0.438 [0.390, 0.507] | 0.139 [0.118, 0.171] | 0.125 | 80.0% | 0.196
B4 · corels | 0.539 [0.441, 0.709] | 0.177 [0.134, 0.251] | 0.287 | 80.0% | 0.280
B6 · drift | 0.537 [0.453, 0.689] | 0.175 [0.136, 0.245] | 0.277 | 80.0% | 0.278
B4 · fft | 0.535 [0.399, 0.740] | 0.171 [0.116, 0.253] | 0.192 | 80.0% | 0.252
B5 · gbt | 0.942 [0.740, 1.203] | 0.261 [0.206, 0.319] | 0.323 | 80.0% | 0.348
B4 · gosdt | 0.519 [0.413, 0.700] | 0.167 [0.120, 0.248] | 0.305 | 80.0% | 0.280
B6 prototype · hierarchical | 0.590 [0.494, 0.689] | 0.203 [0.161, 0.248] | 0.354 | 80.0% | 0.505
B1 · last-stance | 0.829 [0.540, 1.252] | 0.200 [0.138, 0.287] | 0.219 | 80.0% | 0.269
Primary · logistic | 0.513 [0.410, 0.682] | 0.166 [0.119, 0.241] | 0.843 | 80.0% | 0.781
B1 · long-run-mean | 0.518 [0.411, 0.702] | 0.167 [0.119, 0.249] | 0.305 | 80.0% | 0.280
B5 · random-forest | 0.536 [0.430, 0.714] | 0.179 [0.132, 0.255] | 0.193 | 80.0% | 0.261
Primary · ridge | 0.638 [0.449, 0.947] | 0.178 [0.119, 0.266] | 0.196 | 80.0% | 0.241
B4 · rulefit | 0.756 [0.593, 0.985] | 0.247 [0.188, 0.332] | 0.503 | 80.0% | 0.331
B6 · selected | 0.537 [0.453, 0.689] | 0.175 [0.136, 0.245] | 0.277 | 80.0% | 0.278
B5 · tabpfn | 0.526 [0.423, 0.698] | 0.170 [0.123, 0.247] | 0.342 | 80.0% | 0.288
B0 · train-prior | 0.518 [0.411, 0.702] | 0.167 [0.119, 0.249] | 0.305 | 80.0% | 0.280

![Sign risk by coverage](publisher/risk-coverage.png)

Curve (`risk-coverage.csv`) · Episode bootstrap intervals (`aurc.csv`)

AURC averages sign error among accepted questions over all attainable positive coverage levels. Lower is better. Rank by maximum sign probability with question ID breaking ties. Target 80% of distinct questions, rounded to the nearest question. Proper losses use every question.

B4 rule paths for each prediction (`rule-paths.txt`)

### C11 · B3 evidence checks

All 225 cited questions matched earlier training records and reproduced the stored probabilities.
Removing one cited question and retrieving the next available neighbour changed P(negative) in 114 of 225 checks.
This measures reliance on the retrieved records. It cannot establish the truth of a statement or independent corroboration.
Inspect source IDs and removal results (`evidence.csv`)

### External floors · covered questions only

| Model | Covered | Coverage | P(negative) log loss | Brier | Sign accuracy |
|---|---:|---:|---:|---:|---:|
| B2 · camp-line (`camp-line.csv`) | 0/45 | 0.0% | — | — | — |
| B0 · population (no linked distributions) | — | — | — | — | — |

Missing positions are abstentions. Covered-only scores cannot establish the full B1–B3 comparison.

## With caption excerpts (sensitivity)

54 validation questions across 15 episodes yielded 96 stance labels.

Question-weighted shares were 19.2% negative, 6.5% balanced and 74.3% positive.
Inner selection chose fold 1 drift, fold 2 drift, fold 3 drift.

| Model | P(negative) log loss | Δ vs drift [95% CI] | Brier | Brier skill | Sign macro-F1 | Balanced accuracy | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 · chance | 0.539 | +0.013 [-0.086, +0.075] | 0.175 | -0.042 | 0.249 | 0.282 | 1.000 |
| B3 · content | 0.472 | -0.054 [-0.179, +0.051] | 0.150 | 0.110 | 0.337 | 0.357 | 1.000 |
| B4 · corels | 0.512 | -0.013 [-0.058, +0.022] | 0.165 | 0.015 | 0.280 | 0.325 | 1.000 |
| B6 · drift | 0.526 | +0.000 [+0.000, +0.000] | 0.168 | 0.000 | 0.264 | 0.257 | 0.704 |
| B4 · fft | 0.532 | +0.006 [-0.071, +0.091] | 0.167 | 0.003 | 0.284 | 0.333 | 1.000 |
| B5 · gbt | 1.034 | +0.509 [+0.246, +0.868] | 0.257 | -0.529 | 0.271 | 0.328 | 1.000 |
| B4 · gosdt | 0.503 | -0.023 [-0.053, -0.004] | 0.160 | 0.048 | 0.284 | 0.333 | 1.000 |
| B6 prototype · hierarchical | 0.582 | +0.056 [-0.098, +0.153] | 0.198 | -0.180 | 0.331 | 0.373 | 1.000 |
| B1 · last-stance | 0.756 | +0.231 [-0.011, +0.481] | 0.190 | -0.130 | 0.456 | 0.464 | 1.000 |
| Primary · logistic | 0.505 | -0.021 [-0.067, +0.010] | 0.161 | 0.041 | 0.109 | 0.333 | 0.981 |
| B1 · long-run-mean | 0.503 | -0.023 [-0.052, -0.004] | 0.160 | 0.048 | 0.284 | 0.333 | 1.000 |
| B5 · random-forest | 0.515 | -0.011 [-0.138, +0.067] | 0.168 | 0.001 | 0.267 | 0.283 | 1.000 |
| Primary · ridge | 0.702 | +0.176 [+0.065, +0.368] | 0.185 | -0.098 | 0.280 | 0.325 | 1.000 |
| B4 · rulefit | 0.682 | +0.157 [-0.014, +0.285] | 0.221 | -0.318 | 0.316 | 0.335 | 1.000 |
| B6 · selected | 0.526 | +0.000 [+0.000, +0.000] | 0.168 | 0.000 | 0.264 | 0.257 | 0.704 |
| B5 · tabpfn | 0.516 | -0.010 [-0.059, +0.017] | 0.165 | 0.020 | 0.284 | 0.333 | 1.000 |
| B0 · train-prior | 0.503 | -0.023 [-0.052, -0.004] | 0.160 | 0.048 | 0.284 | 0.333 | 1.000 |

### Decisions per distinct question

| Model | Negative | Balanced | Positive | Abstained |
|---|---:|---:|---:|---:|
| B0 · chance | 14 | 15 | 25 | 0 |
| B3 · content | 2 | 0 | 52 | 0 |
| B4 · corels | 1 | 0 | 53 | 0 |
| B6 · drift | 0 | 0 | 38 | 16 |
| B4 · fft | 0 | 0 | 54 | 0 |
| B5 · gbt | 10 | 23 | 21 | 0 |
| B4 · gosdt | 0 | 0 | 54 | 0 |
| B6 prototype · hierarchical | 24 | 0 | 30 | 0 |
| B1 · last-stance | 9 | 5 | 40 | 0 |
| Primary · logistic | 53 | 0 | 0 | 1 |
| B1 · long-run-mean | 0 | 0 | 54 | 0 |
| B5 · random-forest | 6 | 2 | 46 | 0 |
| Primary · ridge | 0 | 1 | 53 | 0 |
| B4 · rulefit | 6 | 0 | 48 | 0 |
| B6 · selected | 0 | 0 | 38 | 16 |
| B5 · tabpfn | 0 | 0 | 54 | 0 |
| B0 · train-prior | 0 | 0 | 54 | 0 |

Matched 80% coverage (`matched-coverage.csv`) is descriptive only. Outer confidence ranks do not determine fitted cutoffs.

### Episode sensitivity

- B0 · chance minus B6 drift ranged from -0.011 to +0.045 after omitting one validation episode at a time.
- B3 · content minus B6 drift ranged from -0.078 to -0.005 after omitting one validation episode at a time.
- B4 · corels minus B6 drift ranged from -0.033 to -0.002 after omitting one validation episode at a time.
- B4 · fft minus B6 drift ranged from -0.013 to +0.027 after omitting one validation episode at a time.
- B5 · gbt minus B6 drift ranged from +0.407 to +0.613 after omitting one validation episode at a time.
- B4 · gosdt minus B6 drift ranged from -0.030 to -0.012 after omitting one validation episode at a time.
- B6 prototype · hierarchical minus B6 drift ranged from +0.015 to +0.103 after omitting one validation episode at a time.
- B1 · last-stance minus B6 drift ranged from +0.144 to +0.279 after omitting one validation episode at a time.
- Primary · logistic minus B6 drift ranged from -0.027 to -0.004 after omitting one validation episode at a time.
- B1 · long-run-mean minus B6 drift ranged from -0.029 to -0.013 after omitting one validation episode at a time.
- B5 · random-forest minus B6 drift ranged from -0.034 to +0.036 after omitting one validation episode at a time.
- Primary · ridge minus B6 drift ranged from +0.121 to +0.209 after omitting one validation episode at a time.
- B4 · rulefit minus B6 drift ranged from +0.125 to +0.195 after omitting one validation episode at a time.
- B6 · selected minus B6 drift ranged from +0.000 to +0.000 after omitting one validation episode at a time.
- B5 · tabpfn minus B6 drift ranged from -0.020 to +0.006 after omitting one validation episode at a time.
- B0 · train-prior minus B6 drift ranged from -0.029 to -0.013 after omitting one validation episode at a time.

### Secondary five-class results

| Model | Five-class macro-F1 | Quadratic weighted κ | MAE |
|---|---:|---:|---:|
| B0 · chance | 0.116 | -0.144 | 1.323 |
| B3 · content | 0.240 | 0.201 | 0.578 |
| B4 · corels | 0.155 | -0.027 | 0.578 |
| B6 · drift | 0.158 | 0.000 | 0.541 |
| B4 · fft | 0.158 | 0.000 | 0.541 |
| B5 · gbt | 0.157 | 0.092 | 0.896 |
| B4 · gosdt | 0.158 | 0.000 | 0.541 |
| B6 prototype · hierarchical | 0.164 | 0.028 | 0.947 |
| B1 · last-stance | 0.259 | 0.191 | 0.658 |
| Primary · logistic | 0.064 | 0.000 | 1.642 |
| B1 · long-run-mean | 0.158 | 0.000 | 0.541 |
| B5 · random-forest | 0.152 | -0.172 | 0.763 |
| Primary · ridge | 0.155 | -0.014 | 0.559 |
| B4 · rulefit | 0.182 | -0.009 | 0.640 |
| B6 · selected | 0.158 | 0.000 | 0.541 |
| B5 · tabpfn | 0.158 | 0.000 | 0.541 |
| B0 · train-prior | 0.158 | 0.000 | 0.541 |

All metrics and paired intervals (`scores.csv`) · Omitted episodes (`loo.csv`) · Fold selection (`selection.csv`) · Predictions (`predictions.csv`) · Earlier neighbours (`neighbors.csv`)

### Outer procedure estimates by episode

Model | Log loss [95% CI] | Brier [95% CI] | AURC | Coverage | Risk at target
---|---:|---:|---:|---:|---:
B0 · chance | 0.539 [0.474, 0.634] | 0.175 [0.144, 0.221] | 0.627 | 79.6% | 0.641
B3 · content | 0.472 [0.384, 0.618] | 0.150 [0.114, 0.203] | 0.179 | 79.6% | 0.234
B4 · corels | 0.512 [0.406, 0.676] | 0.165 [0.119, 0.237] | 0.221 | 79.6% | 0.292
B6 · drift | 0.526 [0.401, 0.716] | 0.168 [0.115, 0.248] | 0.198 | 79.6% | 0.203
B4 · fft | 0.532 [0.374, 0.736] | 0.167 [0.105, 0.246] | 0.286 | 79.6% | 0.269
B5 · gbt | 1.034 [0.655, 1.560] | 0.257 [0.167, 0.376] | 0.687 | 79.6% | 0.609
B4 · gosdt | 0.503 [0.391, 0.673] | 0.160 [0.110, 0.236] | 0.302 | 79.6% | 0.269
B6 prototype · hierarchical | 0.582 [0.483, 0.682] | 0.198 [0.154, 0.239] | 0.418 | 79.6% | 0.489
B1 · last-stance | 0.756 [0.456, 1.079] | 0.190 [0.132, 0.254] | 0.230 | 79.6% | 0.269
Primary · logistic | 0.505 [0.391, 0.659] | 0.161 [0.111, 0.231] | 0.800 | 79.6% | 0.817
B1 · long-run-mean | 0.503 [0.390, 0.675] | 0.160 [0.110, 0.237] | 0.302 | 79.6% | 0.269
B5 · random-forest | 0.515 [0.439, 0.633] | 0.168 [0.133, 0.220] | 0.207 | 79.6% | 0.284
Primary · ridge | 0.702 [0.499, 1.022] | 0.185 [0.125, 0.272] | 0.249 | 79.6% | 0.233
B4 · rulefit | 0.682 [0.526, 0.853] | 0.221 [0.164, 0.284] | 0.428 | 79.6% | 0.354
B6 · selected | 0.526 [0.401, 0.716] | 0.168 [0.115, 0.248] | 0.198 | 79.6% | 0.203
B5 · tabpfn | 0.516 [0.411, 0.671] | 0.165 [0.117, 0.235] | 0.354 | 79.6% | 0.311
B0 · train-prior | 0.503 [0.390, 0.675] | 0.160 [0.110, 0.237] | 0.302 | 79.6% | 0.269

![Sign risk by coverage](inclusive/risk-coverage.png)

Curve (`risk-coverage.csv`) · Episode bootstrap intervals (`aurc.csv`)

AURC averages sign error among accepted questions over all attainable positive coverage levels. Lower is better. Rank by maximum sign probability with question ID breaking ties. Target 80% of distinct questions, rounded to the nearest question. Proper losses use every question.

B4 rule paths for each prediction (`rule-paths.txt`)

### C11 · B3 evidence checks

All 270 cited questions matched earlier training records and reproduced the stored probabilities.
Removing one cited question and retrieving the next available neighbour changed P(negative) in 138 of 270 checks.
This measures reliance on the retrieved records. It cannot establish the truth of a statement or independent corroboration.
Inspect source IDs and removal results (`evidence.csv`)

### External floors · covered questions only

| Model | Covered | Coverage | P(negative) log loss | Brier | Sign accuracy |
|---|---:|---:|---:|---:|---:|
| B2 · camp-line (`camp-line.csv`) | 0/54 | 0.0% | — | — | — |
| B0 · population (no linked distributions) | — | — | — | — | — |

Missing positions are abstentions. Covered-only scores cannot establish the full B1–B3 comparison.
