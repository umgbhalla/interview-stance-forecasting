> Historical TRAIN snapshot. Drift is labelled B6 under the owner mapping. CSV links require private dataset access.

# C7 and C11 supplement to #4756

**Headline** TRAIN publisher outer CV, selected procedure (B6 drift in every fold).
P(negative) log loss 0.5370 [0.4532, 0.6886],
Brier 0.1748 [0.1360, 0.2448].
These are provisional labels and only 6 episodes. The overlapping fit windows and few clusters limit precision.
The intervals resample validation episodes 1,000 times with seed 0, holding forecasts fixed.
Each question has equal mass divided among its labels. Inclusive is a sensitivity analysis.
Logistic is a challenger. Its outer skill of 5.2308% motivates the rounded five-point planning effect.
No held-out data entered this analysis.

## Power decision

Held-out is **descriptive only**. Below 50% power at five points in the 24-question scenario,
the headline stays with outer episode CV. Power at the unrounded challenger effect is 3.47%.

Scenario | Questions | No negatives | Power at +5 points | MC SE | 50% MDE | 80% MDE | 80% MDE allowing one class
---|---:|---:|---:|---:|---:|---:|---:
caption-heavy | 24 | 35.38% | 3.41% | 0.18% | 84% | unreached | 87%
sparse | 10 | 59.11% | 3.39% | 0.18% | unreached | unreached | 82%
dense | 80 | 4.67% | 2.07% | 0.14% | 77% | 94% | 92%

MDE is the first simulated relative Brier reduction reaching the target on a five-point grid refined to one point at crossings.
Unreached includes testing a perfect forecast. The last column removes the requirement for both outcomes.
The three assumed allocations over ten episodes are eight singles plus two eights, ten singles and ten eights.
Episode rates follow independent beta distributions with mean 5% and intraclass correlation 0.10.
Each question has a Bernoulli outcome and two Gaussian signals with unit residual variance and correlation 0.5.
Signal means are zero for nonnegatives and d for negatives. Use Bayes probabilities for the marginal prevalence.
Reference d is 0.5. Solve challenger d for the desired population skill against this synthetic reference.
For each of 10,000 trials (seed 20261212), swap paired losses within whole episodes.
Require a positive sum of reference minus challenger losses, both outcomes and a two-sided exact swap p ≤ 0.05.
The test assumes exchangeability under the null. Power depends on the assumed forecast pair and episode mix.
[Simulation grid](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-tab/host-power/power.csv)

Target 80% coverage by batch for selective reporting. The original fitted abstention threshold stays frozen.
The curve uses forced sign decisions before abstention. It does not tune thresholds on labels.

## publisher

### Outer procedure estimates by episode

Model | Log loss [95% CI] | Brier [95% CI] | AURC | Coverage | Risk at target
---|---:|---:|---:|---:|---:
drift | 0.537 [0.453, 0.689] | 0.175 [0.136, 0.245] | 0.277 | 80.0% | 0.278
logistic | 0.513 [0.410, 0.682] | 0.166 [0.119, 0.241] | 0.843 | 80.0% | 0.781
selected | 0.537 [0.453, 0.689] | 0.175 [0.136, 0.245] | 0.277 | 80.0% | 0.278

![Sign risk by coverage](publisher/risk-coverage.png)

[Curve](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-tab/host-power/publisher/risk-coverage.csv) · [Episode bootstrap intervals](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-tab/host-power/publisher/aurc.csv)

AURC averages sign error among accepted questions over all attainable positive coverage levels. Lower is better. Rank by maximum sign probability with question ID breaking ties. Target 80% of distinct questions, rounded to the nearest question. Proper losses use every question.
## inclusive

### Outer procedure estimates by episode

Model | Log loss [95% CI] | Brier [95% CI] | AURC | Coverage | Risk at target
---|---:|---:|---:|---:|---:
drift | 0.526 [0.401, 0.716] | 0.168 [0.115, 0.248] | 0.198 | 79.6% | 0.203
logistic | 0.505 [0.391, 0.659] | 0.161 [0.111, 0.231] | 0.800 | 79.6% | 0.817
selected | 0.526 [0.401, 0.716] | 0.168 [0.115, 0.248] | 0.198 | 79.6% | 0.203

![Sign risk by coverage](inclusive/risk-coverage.png)

[Curve](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-tab/host-power/inclusive/risk-coverage.csv) · [Episode bootstrap intervals](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-tab/host-power/inclusive/aurc.csv)

AURC averages sign error among accepted questions over all attainable positive coverage levels. Lower is better. Rank by maximum sign probability with question ID breaking ties. Target 80% of distinct questions, rounded to the nearest question. Proper losses use every question.
