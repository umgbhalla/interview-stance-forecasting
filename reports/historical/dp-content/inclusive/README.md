> **Retired TRAIN experiment · split 4530.** Sonnet predictions entered the historical comparison and hybrid features. Keep llm, llm-prior and hybrid-tree as references only. This archive cannot be used for model selection.

# Ben Affleck · inclusive train-only cross-validation

**Provisional.** The 50-record hand check is pending. No held-out answers were used.
The targets are extracted opinions. These scores measure agreement with machine labels.

| Group | Twin | N | Abstained | Macro-F1 [95% CI] | Δ vs majority [95% CI] | Accuracy [95% CI] | Δ vs majority [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| all | content | 138 | 40 | 0.194 [0.145, 0.275] | 0.042 [-0.010, 0.098] | 0.362 [0.290, 0.442] | -0.246 [-0.341, -0.159] |
| all | dynamic | 138 | 0 | 0.191 [0.158, 0.259] | 0.039 [0.004, 0.080] | 0.536 [0.449, 0.616] | -0.072 [-0.145, 0.000] |
| all | last-stance | 138 | 0 | 0.185 [0.149, 0.233] | 0.034 [-0.020, 0.072] | 0.449 [0.370, 0.536] | -0.159 [-0.261, -0.065] |
| all | majority | 138 | 0 | 0.151 [0.140, 0.200] | 0.000 [0.000, 0.000] | 0.609 [0.536, 0.688] | 0.000 [0.000, 0.000] |
| all | tree | 138 | 0 | 0.189 [0.156, 0.257] | 0.038 [0.003, 0.077] | 0.551 [0.471, 0.630] | -0.058 [-0.123, 0.000] |
| all | random-forest | 138 | 0 | 0.199 [0.164, 0.273] | 0.048 [0.010, 0.089] | 0.522 [0.442, 0.601] | -0.087 [-0.167, -0.007] |
| all | fft | 138 | 0 | 0.097 [0.061, 0.150] | -0.054 [-0.103, -0.008] | 0.159 [0.109, 0.225] | -0.449 [-0.543, -0.355] |
| all | corels | 138 | 0 | 0.151 [0.140, 0.200] | 0.000 [0.000, 0.000] | 0.609 [0.536, 0.688] | 0.000 [0.000, 0.000] |
| all | rulefit | 138 | 0 | 0.164 [0.123, 0.228] | 0.013 [-0.033, 0.059] | 0.341 [0.261, 0.420] | -0.268 [-0.362, -0.181] |
| all | gosdt | 138 | 0 | 0.151 [0.140, 0.200] | 0.000 [0.000, 0.000] | 0.609 [0.536, 0.688] | 0.000 [0.000, 0.000] |
| all | tabpfn | 138 | 0 | 0.151 [0.140, 0.200] | 0.000 [0.000, 0.000] | 0.609 [0.536, 0.688] | 0.000 [0.000, 0.000] |
| all | llm-prior | 138 | 25 | 0.229 [0.187, 0.309] | 0.077 [0.038, 0.125] | 0.536 [0.449, 0.623] | -0.072 [-0.152, 0.000] |
| all | llm | 138 | 0 | 0.193 [0.158, 0.262] | 0.041 [0.006, 0.082] | 0.536 [0.457, 0.616] | -0.072 [-0.145, 0.000] |
| all | hybrid-tree | 138 | 0 | 0.189 [0.156, 0.257] | 0.038 [0.003, 0.077] | 0.551 [0.471, 0.630] | -0.058 [-0.123, 0.000] |

![Train CV](twins.png)

[Coverage chart](coverage.png) · [Full breakdown](scorecard.md) · [JSON](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/inclusive/scorecard.json) · [Fold predictions](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/inclusive/predictions.csv) · [Per-topic accuracy](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/inclusive/topics.csv) · [Abstentions](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/inclusive/abstentions.csv) · [Missing hybrid inputs](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/inclusive/hybrid_inputs.csv)

## Data quality

- The 47 training episodes used 15 publisher labels, 32 caption excerpts. Only the inclusive track uses caption excerpts, whose speakers lack an independent check.
- 36 episodes yielded 351 records. The other bucket contains 26 (7.4%). Its records can refer to different issues.
- Haiku and Sonnet both supplied usable labels on 50 of 50 topic-stratified audit rows. They agreed on topic for 39, stance for 42 and both for 36 of those pairs.
- Exact span failures totaled 5 across initial, retry and audit calls.
- No-transcript leak probes matched 38 (Haiku) and 29 (Sonnet) of 138 validation labels. Either match flags a row as leaked (44 total). A match can occur by chance.

## Expanding windows

| Fold | Fit through | Fit N | First validation record | Last validation record | Validation N |
|---|---|---:|---|---|---:|
| 1 | 2012-10-19 | 213 | 2012-11-02 | 2016-02-10 | 91 |
| 2 | 2016-02-10 | 304 | 2016-03-24 | 2020-03-04 | 33 |
| 3 | 2020-03-04 | 337 | 2020-03-05 | 2023-04-14 | 14 |

Four consecutive blocks of distinct train episode dates keep ties together.
Each fit uses all blocks before the validation block. Each validation T1 row supplies one target.
Twins receive topic and date only. Content queries use a neutral topic template.
Each fold rebuilds T2 histories, T3 axis assignments and the BGE cosine cutoff.
Dynamic weights prior topic stances using the fitted axis forecasts. Topics without an axis use unweighted votes.
The topic vocabulary was fixed across train. Coverage means the topic occurred in the fit window.
Abstentions count as errors. Empty prediction cells are abstentions. Zero is a balanced stance. The hybrid uses −3 only as a missing quote feature. Macro-F1 averages active stance labels.
Intervals use 1,000 paired question bootstrap draws with seed 0. Repeated topics and episodes can make these intervals too narrow.

Frozen split SHA-256 `61cc1b5634c3cb9bad04babd3207efeefd567a39e7f2265603f4fd819c4d0e04`

## Topic distribution

| Train topic | Records | Share |
|---|---:|---:|
| Quality of a film or show overall | 30 | 8.5% |
| Talent or performance of an actor | 20 | 5.7% |
| Skill of directors and other filmmakers | 9 | 2.6% |
| Directing and production techniques | 18 | 5.1% |
| Writing and adapting stories | 10 | 2.8% |
| Value of historical accuracy and research | 1 | 0.3% |
| Appeal or complexity of fictional characters | 13 | 3.7% |
| Artistic merit of a genre or story theme | 14 | 4.0% |
| Creative collaboration and trust on set | 7 | 2.0% |
| Acting as a craft and career | 19 | 5.4% |
| Studio economics and commercial pressures | 5 | 1.4% |
| Fame and public attention | 11 | 3.1% |
| Quality and fairness of media coverage | 8 | 2.3% |
| Value of reviews and criticism | 4 | 1.1% |
| Career opportunities and creative ambition | 8 | 2.3% |
| Personal growth and coping with setbacks | 6 | 1.7% |
| Character and integrity of individuals | 27 | 7.7% |
| Friendship and mutual support | 4 | 1.1% |
| Marriage and romantic relationships | 6 | 1.7% |
| Parenting and family life | 5 | 1.4% |
| Sports and fan culture | 6 | 1.7% |
| Community and local development | 6 | 1.7% |
| Political leadership and candidates | 31 | 8.8% |
| Party loyalty and partisanship | 6 | 1.7% |
| Civility in political debate | 8 | 2.3% |
| Public spending and taxation | 3 | 0.9% |
| War and military intervention | 11 | 3.1% |
| National security and intelligence | 3 | 0.9% |
| International aid and human rights | 21 | 6.0% |
| Fair pay and economic opportunity | 5 | 1.4% |
| other | 26 | 7.4% |
