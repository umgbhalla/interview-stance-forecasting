# Ben Affleck · exploratory one-person item-response model

**P8 did not demonstrate an improvement over uniform or P3.** This is
a third look at the same test set, requested after the original outcome
was known. The [registered comparison](../../terminal/README.md) remains
the only primary result.

## Third-look results

P8 issued probabilities of a negative sign given an eligible on-target
stance. Lower log loss is better. Differences subtract the comparator
from P8. The intervals are paired 95% appearance-bootstrap intervals.

| Window | Questions | Appearances | Log loss | vs uniform [95% CI] | vs P3 [95% CI] | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| W_A | 4 | 2 | .3363 | −.0980 [−.1041, −.0798] | −.0081 [−.0512, +.0062] | .0846 | .2027 |
| W_B | 86 | 6 | .6029 | −.0094 [−.0724, +.0112] | +.0108 [−.0025, +.0478] | .2077 | .1143 |
| Pooled | 90 | 8 | .5910 | −.0134 [−.0775, +.0091] | +.0099 [−.0027, +.0377] | .2022 | .1182 |

The 130 stances share 90 units of question weight. Only two appearances
contribute to W_A. The 1,000 seed-0 bootstrap draws resample whole
appearances. With eight clusters overall, these intervals are coarse.
P8's pooled calibration error was higher than P3's .0923 and uniform's
.0463. This comparison cannot establish how well the model transfers
to other people or predicts whether a stance exists.

| Exploratory family vs uniform | Raw two-sided bootstrap p | Holm-adjusted p |
|---|---:|---:|
| P7a | .4915 | .8591 |
| P8 | .4296 | .8591 |

These two pooled comparisons form the family requested in #5443.
The earlier [P7 report](../../secondary/p7/README.md) used a different
two-test family. This adjustment uses the saved P7 tail probability.
It doubles the smaller inclusive bootstrap tail with a plus-one correction,
then applies Holm to the two raw probabilities. Adjustment cannot undo
test-set reuse. No primary decision changed.

## Model

P8 implements the one-person formulation in research/notes.md §3.
For question q, year t, appearance e and medium m,

```text
logit P(negative) = theta[t] + w · x[q] + u[e] + v[m]
theta[t] = theta[t-1] + innovation[t]
```

The discrimination is fixed at one. The annual intercept describes
negativity on this task. A single person cannot identify a comparative
ideological scale. This adapts the year walk, cold-item regression and
context effects in notes [8–10]. It does not reproduce the original
multi-person studies.

The feature vector contains frozen BGE-small host embeddings projected
onto up to 32 principal components, host topic parent and nested leaf,
and pre-answer occasion. The fit prefix alone determines the projection
and standardization. Components are divided by the square root of their
count. Root topics have no extra leaf effect. Gaussian standard deviations
are 1.5 for the initial intercept, .75 for parent and .5 each for leaf,
occasion, appearance and medium. No LLM predicts or evaluates the answer.

The latent Gaussian model uses a Laplace approximation. Annual innovation
variance is estimated separately from each fit prefix by maximizing
approximate marginal likelihood over the existing annual standard
deviation grid of 0, .0625, .125, .25, .5 and 1. The fit chose **zero**
in every outer prefix and on all TRAIN. This favors a constant intercept
within this specification. It does not prove that the person's views
are stable. A synthetic shift test selects positive variance.

For a new appearance, its offset has zero covariance with TRAIN, but
its variance enters the predictive distribution. The model integrates
this uncertainty and future year shocks by 24-node Hermite quadrature.

## TRAIN context

The #5307 full cohort includes 654 stances on 336 questions. Four
expanding windows evaluate 327 stances from 149 questions across 26
appearances. The three inner folds use the same 1-SE rule for the
embedding coefficient scale (.25, .5 or 1). All four prefixes selected
.25. The expanded selector considers P8 after P4 and before the original
P6 stack. P7 rows are saved diagnostics outside that selector. The
selections remained uniform, uniform, prior and uniform. P5 lacks the
required 30 verified peer items.

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.uniform | 0.5817 | 0.6213 | 0.5322 | 0.6687 | 0.5984 | 0.5559–0.6434 | 0.2039 | 0.0549 |
| P0.prior | 0.5801 | 0.6203 | 0.5203 | 0.6777 | 0.5963 | 0.5475–0.6470 | 0.2029 | 0.0388 |
| P0.persistence | 0.5192 | 0.6475 | 0.5200 | 0.7743 | 0.6036 | 0.5435–0.6662 | 0.2068 | 0.0543 |
| P1 | 0.5317 | 0.6413 | 0.4610 | 0.8604 | 0.6030 | 0.5107–0.6998 | 0.2023 | 0.0637 |
| P2 | 0.5836 | 0.6197 | 0.4992 | 0.6844 | 0.5934 | 0.5392–0.6507 | 0.2017 | 0.0343 |
| P3 | 0.5631 | 0.6171 | 0.4618 | 0.6677 | 0.5771 | 0.5124–0.6380 | 0.1941 | 0.0684 |
| P4 | 0.5464 | 0.6382 | 0.4830 | 0.6852 | 0.5879 | 0.5245–0.6497 | 0.1987 | 0.0832 |
| P6 | 0.5594 | 0.6178 | 0.4708 | 0.6936 | 0.5816 | 0.5187–0.6435 | 0.1962 | 0.0362 |
| selected | 0.5817 | 0.6213 | 0.5203 | 0.6687 | 0.5960 | 0.5493–0.6456 | 0.2028 | 0.0511 |
| P5 | — | — | — | — | unavailable | — | — | — |
| P7a | 0.5734 | 0.5987 | 0.4866 | 0.6763 | 0.5787 | 0.5137–0.6382 | 0.1956 | 0.0305 |
| P7b | 0.8473 | 1.0939 | 0.6420 | 0.8892 | 0.9092 | 0.7008–1.1111 | 0.2597 | 0.2143 |
| P8 | 0.5780 | 0.6256 | 0.4597 | 0.6726 | 0.5846 | 0.5197–0.6459 | 0.1975 | 0.0518 |
| 1-SE with P8 | 0.5817 | 0.6213 | 0.5203 | 0.6687 | 0.5960 | 0.5493–0.6456 | 0.2028 | 0.0511 |

[TRAIN scores](scores.csv) · [Inner decisions](folds.json) · [TRAIN comparisons](comparisons.json) · [Fit receipt](fit.json) · [Saved third-look results](exploratory.json)

The two TRAIN replays produced byte-identical predictions and fit
receipts. Only the TRAIN fit supplied the P8 forecasts. The single
exploratory evaluation used the same frozen inputs and aligned both
comparators to the saved primary deltas and intervals. It did not update
the model from either window. The third look is consumed.
