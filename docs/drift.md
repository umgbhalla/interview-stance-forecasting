# C8 negativity drift

The baseline forecasts the probability of a negative stance. It also
supplies one feature to the hierarchical logistic challenger. The old
per-topic axis predictor is excluded from candidate selection.

```python
from decode_predict.drift import DriftTwin

drift = DriftTwin()
drift.fit(train)
x_train = drift.predict_neg(train)
x_valid = drift.predict_neg(questions)
sign_probabilities = drift.predict_proba(questions)
```

Pass frozen training rows with episode_id, date and stance from −2 to +2.
Pass question dates, episode IDs and optional domain and format columns.
Supply these tags from the host question or known metadata only. Examples
include politics or film for domain and radio or panel for format. Never infer
these tags from answer text or the old answer-derived T4 questions.
Sign columns are negative, neutral and positive. For the secondary five-class
comparison, predict_stance_proba returns columns −2 through +2.

## Baseline

Each episode has unit mass divided equally among its records. Its weight
halves every five years, measured at the query date. Every row excludes
its own episode, its entire UTC date and all later dates. This rule also
applies to feature construction on the training frame. A held-out prefix
stays frozen throughout each validation block.

The pooled rate starts with half a count per sign, split evenly over
the two nonzero magnitudes for each sign. Domain and format rates each
shrink toward that pooled distribution with three pseudo-episodes.
The joint cell shrinks toward the mean of both margins. One available
margin works alone. Absent or unseen tags fall back to the pooled rate.
The half-life and pooling strength are fixed pilot assumptions.

## Hierarchical challenger

HierarchicalNegativity uses a Gaussian random walk on annual log odds,
random intercepts for domain, format and episode, and standardized slopes
for drift and explicitly supplied numeric host features. The CV adapter
accepts q_controversy, q_length and q_framing when numeric. The Gaussian
prior standard deviations in log odds are 1.5 for the initial intercept,
0.25 per year, 0.75 for domain and episode effects, and 0.5 for format
and slopes. Laplace inference and 24-point Gaussian quadrature integrate
forecast uncertainty, including unseen episode effects. Prediction
requires new episodes strictly after the fit period.

The train report compares log loss and Brier skill against drift. It uses
1,000 paired whole-episode bootstrap draws for log-loss deltas. The
secondary five-class report uses hard labels and record resampling.

## Training-only check

On frozen split 4530 the original tables lack host tags. This check
therefore exercises pooled drift and the hierarchical time, episode and
drift terms. Domain, format and question effects have fixture coverage.

| Track | Rows | B1 drift log loss | B6 prototype log loss | B1 drift Brier | B6 prototype Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Publisher | 156 | 0.6085 | 0.6087 | 0.2077 | 0.2091 |
| With captions | 138 | 0.5476 | 0.5689 | 0.1816 | 0.1904 |

The 95% intervals for challenger minus drift log loss were −0.1290 to
+0.0897 and −0.0106 to +0.0609 respectively. Keep drift as the baseline.
No held-out labels were used.

## C9 ladder mapping for revision 24

B1 includes the last stance, the person's historical mode and the decayed
rate. These use the person's own history. A population estimate needs an
external population, so the personal majority cannot stand in for B0.
The hierarchical annual random walk is a B6 prototype. It has one subject
and cannot establish a comparable person vector across a panel or a
change of belief. The archived two-axis model remains outside selection.

| Rung | Current implementation |
| --- | --- |
| B0 | No chance or population result in the current train report |
| B1 | Last stance, personal majority and drift |
| B2 | No independent camp or peer baseline yet |
| B3 | Content retrieval |
| B4 | Tree, extracted-feature hybrid tree, FFT, CORELS, GOSDT and RuleFit |
| B5 | Random forest and TabPFN |
| B6 | Hierarchical negativity prototype on the probability scorecard |

Drift is the development comparison. Establishing the C9 floor also requires
the best B1, B2 and B3 results on the same items. The current training runs
cannot supply that floor. Keep C7 families F1 through F4 separate once the
audit and preregistration gates open. Historical C10 outputs cannot enter
C9 features. C11 prediction scores do not establish evidence quality.
