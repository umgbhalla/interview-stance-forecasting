# Ben Affleck · secondary boosted-tree analysis

**Secondary analysis only.** The fit was frozen before the merged sealed
labels existed. Its registration was withdrawn. This is a second look at the same
test set. The [registered M0 versus M1 result](../../terminal/README.md)
remains the sole primary comparison.

## Second look · sealed results

P7a scored **0.5936** in pooled log loss. It fell between uniform
(0.6044) and P3 (0.5811). Both paired intervals include zero. This
comparison does not establish an improvement over either comparator.
P7a had lower pooled calibration error than either comparator, but the
estimate rests on eight appearances.

| Window | Questions | Appearances | P7a log loss | P7a − uniform [95% CI] | P7a − P3 [95% CI] | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| W_A | 4 | 2 | .409909 | −.024438 [−.074240, −.007837] | +.065471 [−.045629, +.102504] | .114900 | .268936 |
| W_B | 86 | 6 | .602141 | −.010193 [−.021998, +.028897] | +.010045 [−.019932, +.099160] | .205997 | .019553 |
| Pooled | 90 | 8 | .593598 | −.010826 [−.023851, +.022469] | +.012508 [−.018269, +.096867] | .201948 | .030636 |

The [one-time secondary evaluation](results.json) used 130 eligible
stances. Each question had total weight one. The paired percentile
intervals use the original 1,000 whole-appearance draws with seed 0.
The comparator forecasts were reconstructed to pair the differences.
Their deltas and interval endpoints matched the frozen primary results.

For transparency, the withdrawn addendum’s two-comparison Holm family
gives **adjusted p = .4915 for P7a versus uniform** (raw .4915) and
.0160 for P3 versus uniform (raw .0080). The descriptive P7a versus
P3 contrast lies outside that family (raw .7053). These are approximate
two-sided bootstrap tail probabilities, doubling the smaller inclusive
tail after adding one to numerator and denominator, capped at one.
The adjustment cannot undo test-set reuse or change the primary decision.
The two windows are descriptive. In particular W_A has only two clusters.

The runner verified the [primary input hashes](../../terminal/inputs.json)
and blind index `635e03678dd1e8752024f07addde236e81b13c4fad9d205001eb19b63093e71b`.
Only frozen question packets supplied BGE inputs. No answer text entered
the features. Neither window updated the TRAIN history. The secondary
evaluation is consumed. Use the saved aggregates without rerunning it.

## Freeze and provenance

On December 12, 2026 the grid commit 8d99b1b preceded fitting. Commit
57164a2a6ac9d1cacd557dcc13254058aee67c63 recorded the fit at **15:19:36 UTC**.
The frozen labels-sealed.parquet file (SHA256 9cdeab81…) was created
at **15:25:35 UTC**, 359 seconds later, according to the local filesystem.
This establishes the ordering of those two artifacts. It does not establish
when each individual coder finished tagging.

Both historical files were extracted verbatim from Git. The 84-cell P3
model and uniform baseline retain their original registration.

| Withdrawn record | SHA256 |
|---|---|
| [Historical addendum](history/P7-addendum.md) | `365a67e27098aef1fe48863f0f97806b54791f4340c8f97acf19e95eaf439796` |
| [Fit receipt](history/m2-fit.json) | `4dabb10d8da446079da445dbdfce9aa0e17fc597fbc59fa3e53b1f1d10854e8f` |

The receipt contained digests. We reconstructed the five LightGBM 4.7.0
boosters on the frozen TRAIN inputs, using exactly the historical code.
The preprocessing state and **all five serialized model digests matched**.
The [model text files](models/) use the receipt's JSON-string hashing
convention. No hyperparameter was changed. The five probabilities are
averaged. Each booster uses depth 3, learning rate 0.03 and eight trees.
The seeds are 11, 23, 37, 53 and 71.

## TRAIN rolling comparison

The saved forecasts cover the same 327 signs, 149 questions and 26
appearances as the [host-topic comparison](../../paths/host-topics/README.md).
W1–W4 begin in 2011, 2013, 2016 and 2019. Hyperparameters and early
stopping used only expanding windows inside each training prefix.
The criterion was question-weighted negative log loss for the five-seed
mean probability. LightGBM won each inner comparison and the all-TRAIN
selection. The MLP remains a TRAIN diagnostic. Some MLP fits hit the
fixed 1,000-iteration limit, so their optimization may be incomplete.

| Path | W1 | W2 | W3 | W4 | Pooled | 95% appearance interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | .5817 | .6213 | .5322 | .6687 | .5984 | .5559–.6434 | .2039 | .0549 |
| P3 | .5631 | .6171 | .4618 | .6677 | .5771 | .5124–.6380 | .1941 | .0684 |
| P7a LightGBM | .5734 | .5987 | .4866 | .6763 | .5787 | .5137–.6382 | .1956 | .0305 |
| P7b MLP | .8473 | 1.0939 | .6420 | .8892 | .9092 | .7008–1.1111 | .2597 | .2143 |

| TRAIN log-loss difference | vs uniform [95% CI] | vs P3 [95% CI] |
|---|---:|---:|
| P7a | −.0198 [−.0446, +.0013] | +.0016 [−.0290, +.0315] |
| P7b | +.3108 [+.1252, +.4810] | +.3322 [+.1699, +.4815] |

See the [full TRAIN scores](train/scores.csv), [fold decisions](train/choices.json)
and [original output hashes](train/manifest.json). The historical
[score script](history/score-p7.py) used the then-active receipt location.
The predictions are retained privately. Each question carries unit total
weight across linked stances.

## What the trees use

The model uses a 32-component projection of BGE-small host-question
embeddings. The PCA axes, scaling and category vocabulary come from
distinct questions in the fit prefix. Other inputs include host topic,
occasion, host stance prior, medium, year, elapsed days and earlier
negative rates and leaf counts. Rates and counts use only earlier fit
dates. A new query never updates its own history.

| Feature | Mean absolute TreeSHAP | Share of split gain |
|---|---:|---:|
| Question PC 4 | .07393 | 35.45% |
| Question PC 23 | .03091 | 7.57% |
| Question PC 31 | .01832 | 5.82% |
| Host parent E05 | .01372 | 7.80% |
| Question PC 26 | .01003 | 2.83% |
| Earlier overall negative rate | .00992 | 6.34% |

[TreeSHAP](shap.csv) uses native LightGBM contributions on TRAIN.
Contributions sum to each booster's raw logit including the intercept.
We average signed contributions across seeds before taking question-weighted
mean absolute values. These explain mean logits. The actual forecast
averages probabilities. Principal components are directions in embedding
space and do not have a single assigned meaning.

As a separate check, permuting all embedding dimensions together within
each outer window increased P7a log loss by .01168 on average. Permuting
the parent topic increased it by .00457. The [permutation table](train/importance.csv)
includes both paths. Correlated features can share predictive information.
Neither measure establishes causation.

## Example trees

These are the first two trees from seed 11. Follow **yes** for a true
condition. Thresholds are displayed before standardization. Leaf values
are raw logit contributions and counts are training rows. The first tree
includes the initial score. All eight trees contribute to each booster.

![First tree, splitting on host-question components](tree-1.svg)

![Second tree, using PC 4, parent E05 and history](tree-2.svg)
