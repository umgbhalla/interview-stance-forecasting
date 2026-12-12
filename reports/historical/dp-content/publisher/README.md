> **Retired TRAIN experiment · split 4530.** Sonnet predictions entered the historical comparison and hybrid features. Keep llm, llm-prior and hybrid-tree as references only. This archive cannot be used for model selection.

# Ben Affleck · publisher train-only cross-validation

**Provisional.** The 50-record hand check is pending. No held-out answers were used.
The targets are extracted opinions. These scores measure agreement with machine labels.

| Group | Twin | N | Abstained | Macro-F1 [95% CI] | Δ vs majority [95% CI] | Accuracy [95% CI] | Δ vs majority [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| all | content | 156 | 33 | 0.214 [0.165, 0.290] | 0.065 [0.013, 0.121] | 0.385 [0.308, 0.455] | -0.205 [-0.301, -0.109] |
| all | dynamic | 156 | 11 | 0.209 [0.171, 0.281] | 0.061 [0.025, 0.100] | 0.564 [0.487, 0.641] | -0.026 [-0.077, 0.038] |
| all | last-stance | 156 | 11 | 0.183 [0.151, 0.246] | 0.035 [-0.002, 0.072] | 0.423 [0.346, 0.506] | -0.167 [-0.256, -0.077] |
| all | majority | 156 | 0 | 0.148 [0.136, 0.193] | 0.000 [0.000, 0.000] | 0.590 [0.513, 0.667] | 0.000 [0.000, 0.000] |
| all | tree | 156 | 0 | 0.221 [0.177, 0.305] | 0.073 [0.027, 0.129] | 0.583 [0.506, 0.654] | -0.006 [-0.058, 0.045] |
| all | random-forest | 156 | 0 | 0.220 [0.173, 0.303] | 0.072 [0.024, 0.130] | 0.551 [0.474, 0.628] | -0.038 [-0.103, 0.026] |
| all | fft | 156 | 0 | 0.135 [0.094, 0.197] | -0.013 [-0.061, 0.033] | 0.218 [0.154, 0.288] | -0.372 [-0.462, -0.276] |
| all | corels | 156 | 0 | 0.148 [0.136, 0.193] | 0.000 [0.000, 0.000] | 0.590 [0.513, 0.667] | 0.000 [0.000, 0.000] |
| all | rulefit | 156 | 0 | 0.157 [0.117, 0.223] | 0.008 [-0.032, 0.054] | 0.365 [0.295, 0.436] | -0.224 [-0.301, -0.141] |
| all | gosdt | 156 | 0 | 0.148 [0.136, 0.193] | 0.000 [0.000, 0.000] | 0.590 [0.513, 0.667] | 0.000 [0.000, 0.000] |
| all | tabpfn | 156 | 0 | 0.148 [0.136, 0.193] | 0.000 [0.000, 0.000] | 0.590 [0.513, 0.667] | 0.000 [0.000, 0.000] |
| all | llm-prior | 156 | 28 | 0.221 [0.187, 0.297] | 0.073 [0.036, 0.116] | 0.519 [0.442, 0.596] | -0.071 [-0.154, 0.006] |
| all | llm | 156 | 0 | 0.218 [0.180, 0.293] | 0.070 [0.032, 0.112] | 0.596 [0.519, 0.667] | 0.006 [-0.051, 0.058] |
| all | hybrid-tree | 156 | 0 | 0.221 [0.177, 0.305] | 0.073 [0.027, 0.129] | 0.583 [0.506, 0.654] | -0.006 [-0.058, 0.045] |

![Train CV](twins.png)

[Coverage chart](coverage.png) · [Full breakdown](scorecard.md) · [JSON](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/publisher/scorecard.json) · [Fold predictions](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/publisher/predictions.csv) · [Per-topic accuracy](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/publisher/topics.csv) · [Abstentions](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/publisher/abstentions.csv) · [Missing hybrid inputs](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-content/ben-affleck/historical-4530/publisher/hybrid_inputs.csv)

## Data quality

- The 15 training episodes used 15 publisher labels. Only the inclusive track uses caption excerpts, whose speakers lack an independent check.
- 13 episodes yielded 294 records. The other bucket contains 24 (8.2%). Its records can refer to different issues.
- Haiku and Sonnet both supplied usable labels on 44 of 44 topic-stratified audit rows. They agreed on topic for 34, stance for 37 and both for 31 of those pairs.
- Exact span failures totaled 5 across initial, retry and audit calls.
- No-transcript leak probes matched 36 (Haiku) and 15 (Sonnet) of 156 validation labels. Either match flags a row as leaked (40 total). A match can occur by chance.

## Expanding windows

| Fold | Fit through | Fit N | First validation record | Last validation record | Validation N |
|---|---|---:|---|---|---:|
| 1 | 2004-07-27 | 138 | 2004-07-28 | 2006-09-25 | 52 |
| 2 | 2006-09-25 | 190 | 2012-10-10 | 2013-02-21 | 37 |
| 3 | 2013-02-21 | 227 | 2014-04-16 | 2016-12-19 | 67 |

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
| Quality of a film or show overall | 26 | 8.8% |
| Talent or performance of an actor | 18 | 6.1% |
| Skill of directors and other filmmakers | 7 | 2.4% |
| Directing and production techniques | 17 | 5.8% |
| Writing and adapting stories | 7 | 2.4% |
| Value of historical accuracy and research | 1 | 0.3% |
| Appeal or complexity of fictional characters | 12 | 4.1% |
| Artistic merit of a genre or story theme | 11 | 3.7% |
| Creative collaboration and trust on set | 6 | 2.0% |
| Acting as a craft and career | 19 | 6.5% |
| Studio economics and commercial pressures | 5 | 1.7% |
| Fame and public attention | 11 | 3.7% |
| Quality and fairness of media coverage | 8 | 2.7% |
| Value of reviews and criticism | 4 | 1.4% |
| Career opportunities and creative ambition | 7 | 2.4% |
| Personal growth and coping with setbacks | 3 | 1.0% |
| Character and integrity of individuals | 18 | 6.1% |
| Friendship and mutual support | 3 | 1.0% |
| Marriage and romantic relationships | 6 | 2.0% |
| Parenting and family life | 4 | 1.4% |
| Sports and fan culture | 6 | 2.0% |
| Community and local development | 6 | 2.0% |
| Political leadership and candidates | 27 | 9.2% |
| Party loyalty and partisanship | 6 | 2.0% |
| Civility in political debate | 8 | 2.7% |
| Public spending and taxation | 3 | 1.0% |
| War and military intervention | 11 | 3.7% |
| National security and intelligence | 3 | 1.0% |
| International aid and human rights | 5 | 1.7% |
| Fair pay and economic opportunity | 2 | 0.7% |
| other | 24 | 8.2% |
