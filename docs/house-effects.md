# Ben Affleck TRAIN evidence and medium effects

## How much agreement was observed?

The historical quote screen reproduced **10 agreements in 11 pairs**.
The 60-day rule removes a Live by Night pair 703 days apart. That leaves
seven agreements in seven DNC week pairs and two agreements in three Argo
pairs. Every earlier sign was positive. Predicting positive every time would
achieve the same agreement. Cohen’s κ was zero in both screens.

| Screen | Agreement | Wilson 95% interval assuming independent pairs | Whole-tour bootstrap 95% interval | Tours |
|---|---:|---:|---:|---:|
| Within tour, different episodes | 10/11 (90.9%) | 62.3%–98.4% | 66.7%–100% | 3 |
| Different dates, 1–60 days apart | 9/10 (90.0%) | 59.6%–98.2% | 66.7%–100% | 2 |

The 70%–97% planning interval in the pairing spec corresponds to 18/20.
The bootstrap has only two independent clusters for the 60-day screen.
Individual quotes may contribute more than one pair. These intervals give
little information about generalization. The canonical retest ceiling remains
unestimated. It requires verified same-item links, own-mode evidence,
aligned polarity and independent appearances. Do not divide model scores
by the quote-screen agreement.

The replay checks the #4530 TRAIN hashes, removes TSP-1 episodes p4 and
p17 and uses the archived 349 T1 rows from 34 episodes. It computes local
BGE cosine on quotes with a threshold of 0.70, ignoring machine topic tags.
It uses no R6 data, raw held-out turns, new labels or provider calls.

## What changes when resampling tours?

Using the fixed #4756 outer predictions and signed differences of L2
logistic minus DriftTwin, the estimates were as follows. Negative values
favor logistic. Each interval uses 1,000 paired percentile draws, seed 0,
and equal mass per question. All records of a sampled tour travel together
across validation folds. Neither model was refit.

| Track | Metric | Difference | Episode 95% interval | Tour 95% interval |
|---|---|---:|---:|---:|
| Publisher (6 episodes, 5 tours) | Log loss | −0.0240 | [−0.0559, 0.0022] | [−0.0622, 0.0028] |
| Publisher | Brier | −0.0091 | [−0.0212, 0.0007] | [−0.0236, 0.0009] |
| Inclusive (15 episodes, 11 tours) | Log loss | −0.0209 | [−0.0667, 0.0096] | [−0.0734, 0.0089] |
| Inclusive | Brier | −0.0069 | [−0.0223, 0.0034] | [−0.0244, 0.0030] |

All four tour intervals contain zero. The historical choice stays frozen.
Reproduce both tables with the local archived inputs and cached BGE weights.

```sh
HF_HUB_OFFLINE=1 uv run --offline --locked --all-extras python scripts/retest-proxy.py
```

## Evidence grades

`corroboration.grade_evidence` works on verified TRAIN provenance. Grade each
item at the current response date using the preceding 12 calendar months,
excluding the left endpoint. Only explicit own-mode, verbatim-verified,
attribution-verified SAME_ITEM evidence with known polarity contributes.
Fold duplicates into one appearance and junkets into one tour-day.
A source that contradicts itself supplies no corroborating vote.

- **A** requires independent agreement with at least one TSP-3 interview
  of 20 minutes or longer, self-authored source or TSP-4 testimony.
- **B** requires one such strong source or agreement across different days.
- **C** covers other cases including inferred signs and unverified captions.
- **Contested** marks disagreeing independent sources. Retain them for
  calibration and retest. Only A and B qualify for headline accuracy.

Grades use evidence, so they must never enter predictor features.
No empirical grade counts are claimed before reviewed item and provenance
links exist.

## Medium effects

`house.HouseModel` models negative propensity on a logit scale with a
Gaussian annual random walk (innovation SD 0.25), tour and episode random
intercepts (SD 0.5 each), parent and leaf topic effects (SD 0.5 and 0.25),
and standardized log word count and policy flag (slope SD 0.5). The initial
intercept has SD 1.5. The medium coefficients sum to zero. Their shared
scale has a half-normal prior with SD parameter 0.5. A question contributes
one unit of likelihood, split across the linked signs.

The model integrates over the half-normal scale by Gaussian quadrature
with conditional Laplace approximations. The effects table gives posterior
means, central 95% intervals and episode counts. At forecast time a medium
whose interval contains zero receives the pooled offset zero. Unseen media
also pool. Uncertainty in unseen tours, episodes and future years enters
the predicted probability.

`house.nested_house_cv` compares this challenger with DriftTwin in expanding
TRAIN windows. Within each outer prefix, keep drift unless the reduction
in inner log loss exceeds one tour-bootstrap standard error of the challenger.
Fall back to drift with fewer than two inner tours or only one medium.
Only the outer comparison is returned, with paired tour intervals. The
challenger remains separate from the registered primary selector.

Synthetic checks include strong opposing effects, zero contrasts, repeated
annotations and perturbation of the last validation labels. No real medium
effect has been estimated. R6 is retired. The Way Back has six episodes
with historical T1 rows in the February–March window, including several
junkets. A count of episodes cannot establish six distinct media.
Require reviewed medium and appearance assignments, replacement labels,
and the planned measurement-invariance checks before interpreting effects.
