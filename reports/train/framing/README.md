# Ben Affleck · does question wording matter?

**P11 estimated a 16.4 percentage-point higher probability of a negative stance for negative versus positive invitations** (95% appearance-bootstrap interval +7.8 to +25.6 points). The target is conditional on an eligible on-target stance. The model distinguishes wording through three host-side categories. Two questions with identical codes, topic and occasion still receive identical estimates.

| Negative invitation compared with | Log-odds difference [95% CI] | Odds ratio [95% CI] | Average probability difference in points [95% CI] |
|---|---:|---:|---:|
| Positive | 0.847 [0.416, 1.364] | 2.33 [1.52, 3.91] | +16.4 [+7.8, +25.6] |
| Neutral | 0.727 [0.187, 1.207] | 2.07 [1.21, 3.34] | +14.6 [+3.6, +23.5] |

These are model-based associations. Only **one of 184** distinct parent, leaf, occasion, tone and question-type combinations had both negative and positive invitations. That group contained one of each and six neutral invitations. Most contrasts therefore rely on the additive model extrapolating across groups. The data cannot establish what would happen if an interviewer changed only the wording.

The full model uses 654 stances on 336 distinct TRAIN questions in 41 appearances. Of these questions, 51 invited a negative response, 47 a positive one and 238 were neutral. The contrast changes only the invitation code on each question and averages the resulting probability differences equally across all 336 questions. We refit P11 on 1,000 resamples of whole appearances with seed 0, retaining the same reference questions for standardization. Intervals use the 2.5th and 97.5th percentiles. They condition on the resolved codes and omit coding uncertainty.

## Rolling TRAIN results

| Path | 2011 | 2013 | 2016 | 2019 | Pooled log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| P3 | .5631 | .6171 | .4618 | .6677 | .5771 | .1941 | .0684 |
| P11 | .5539 | .6041 | .4717 | .6750 | .5725 | .1923 | .0686 |
| P12 | .5669 | .6092 | .4978 | .6576 | .5811 | .1957 | .0538 |

The [scoreboard](scores.csv) retains P0–P10. P3 reproduced the saved losses to within 1e-12 across all four expanding windows and pooled. Validation covers 327 stances on 149 questions in 26 appearances. Each question has unit weight divided equally across its stances. P11 improved on P3 in two windows. Its pooled gain of .0046 was smaller than the best model's .0306 standard error. P12 improved over P10 (.5850) but remained above P3.

**W_C has no secondary model.** The [pre-registration](../../prereg/W_C.md) at 15b8d31 applies the one-standard-error rule in order P3, P11, P12. The [selection receipt](receipt.json) records P3 retained. The sole future comparison is frozen P3 versus uniform. No W_A, W_B or W_C data entered this analysis. The existing ASK command continues to use P3.

## Methods and reproduction

Seven batches of blind host-only codes cover all 347 pre-screen question IDs. Before resolution, Opus and Sonnet Cohen kappa was .755 for invitation, .808 for tone and .821 for question type. A blind resolver reviewed 84 disagreements. Only the three final categories enter the models. P11 adds additive Gaussian-regularised coefficients with SD .5 per level to P3. P12 adds one-hot framing to the [P10 design](../court/README.md). Every inner search selected square-root feature sampling and minimum leaf size 10. The receipt uses P10 grid names for those settings.

Run in the synced repository with the original private TRAIN files and a new destination.

```sh
python scripts/framing-train.py --scale LABEL_SCALE_DIR --folder OCCASION_DIR \
  --topics HOST_TOPIC_DIR/final.json --framing HOST_FRAMING_DIR --out runs/framing-replay
```
