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

Each episode has unit mass divided equally among its questions and then among the labels of each question. Without question IDs the mass is divided equally among records. Its weight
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
for drift and explicitly supplied numeric host features. The host adapter learns the vocabulary for each categorical slope in the fit window. Unknown formats use pooled history. The Gaussian
prior standard deviations in log odds are 1.5 for the initial intercept,
0.75 for domain and episode effects, and 0.5 for format
and slopes. Laplace inference and 24-point Gaussian quadrature integrate
forecast uncertainty, including unseen episode effects. Prediction
requires new episodes strictly after the fit period.

The train report compares log loss and Brier skill against drift. It uses
1,000 paired whole-episode bootstrap draws for log-loss deltas. The
secondary five-class report uses hard labels and record resampling.

The model selects the annual innovation standard deviation from 0, 0.0625,
0.125, 0.25, 0.5 and 1 log odds per square root of a year. Each training
prefix maximizes its own Laplace log marginal likelihood. Ties favor
the smaller value. Zero gives a stable intercept. The fit records
`annual_sd` and the grid's `log_evidence`. No validation labels enter this
choice. The random effects are model assumptions, not evidence of belief
change.

## Screened host-question check

Use `host_eval.load_train` with the frozen audit design, then join the
question-only feature table on question_id with many-to-one validation.
Filter to the track before calling the model.

```python
from decode_predict.hierarchical_cv import hierarchical_cv
from decode_predict.host_eval import evaluate_predictions

publisher = rows.loc[rows.attribution_method == "publisher_label"]
predictions = hierarchical_cv(publisher)
scores, leave_one_episode_out = evaluate_predictions(predictions)
```

Both forecasts use earlier episodes and available question format tags.
The challenger adds standardized question length, controversy, target type,
relationship, framing, and prior-question cosine-neighbor negativity.
Cold starts use 1/3 with a separate indicator. Each training question
contributes one Bernoulli observation with its fraction of negative
labels. Each validation question gets one forecast. Its labels share unit
weight. The secondary five-class distribution preserves drift's conditional
proportions inside the negative and nonnegative outcomes. Sign predictions
use the largest probability with full coverage.

Frozen train-host-v1 inclusion IDs and masked features from the 105
eligible questions give three expanding folds after at least five dates.
No prompts or answer-derived T4 features enter this check. Scores are
provisional pending source eligibility and human review.

| Track | Validation questions / episodes | B1 drift log loss | B6 prototype log loss | B1 Brier | B6 Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Publisher | 45 / 6 | 0.5370 | 0.5902 | 0.1748 | 0.2034 |
| With captions | 54 / 15 | 0.5257 | 0.5822 | 0.1680 | 0.1983 |

The 95% episode-bootstrap intervals for B6 minus B1 log loss were
−0.0638 to +0.1557 and −0.0983 to +0.1531. The fitted annual standard
deviations were 0.5, 0, 0 and 0.5, 0.25, 0 respectively. Keep drift.
These scores describe a single-person prototype. They do not verify
the full C9 floor or justify using held-out answers.

## Historical training-only check with fixed annual SD 0.25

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
