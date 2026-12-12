# P3 and P4 for the shared TRAIN scoreboard

The estimand is the probability that one known person's answer to a new host question has negative sign. The two paths were registered in #5114. Both are fixed candidates with no internal tuning. The shared harness owns input pins, mode separation, chronological nested selection, scoring and the final gate. The retired R6 labels are excluded from this work.

```python
from decode_predict.dynamic_paths import p3, p4

probabilities = {"P3": p3(fit, queries), "P4": p4(fit, queries)}
```

Each call returns a one-dimensional NumPy array in query order. Use one row per earlier answer in `fit` with `sign` in −1, 0, +1 and a positive `weight` giving each question unit mass across its labels. Omitting weight counts every answer once. Pass one row per distinct question in `queries`. Both frames need `episode_id`, `date`, `ref_topic_parent` and `ref_topic_leaf` (or the host leaf alias `topic`). Supply `question_id` on both sides for an additional disjointness check. P3 also needs `occasion`. Never supply an answer topic in place of a host tag.

A fit must precede every query by at least one calendar date and share no episodes or questions with it. Split tags in the fit must be TRAIN. The caller checks registry membership. An empty fit returns one third negative. A missing leaf or a leaf equal to its parent has no extra leaf effect. Missing occasions use `other_unknown`. A new leaf can still borrow from its parent. Unseen effects retain their prior uncertainty.

## Model

Both paths use a weighted Bernoulli likelihood for sign below zero. Each logit has independent zero-mean Gaussian offsets at the global, parent and nested leaf levels with standard deviations 1.5, 0.75 and 0.5. Equal latent cells share the summed negative mass and total weight. Both paths integrate the predictive distribution with 24-node Gauss–Hermite quadrature after a Laplace approximation. This is approximate Bayesian inference.

- **P3** adds an occasion effect (SD 0.5), a parent-by-occasion effect (0.5) and a nested leaf-by-occasion effect (0.35). A reversal by occasion can be learned separately for each topic. This candidate has no time drift.
- **P4** adds independent Gaussian random walks at parent and nested leaf levels, anchored at the first fit date. Over a gap of d days, increment variance is SD² × d / 365.25 with annual SD 0.25 and 0.35 respectively. Two dates share innovations only up to the earlier date. At forecast time, future innovations increase uncertainty. This candidate ignores occasion. It models the negative-sign logit directly, without fitting an item discrimination panel.

## Checks

Run `uv run --offline --locked --all-extras pytest -q tests/test_dynamic_paths.py tests/test_drift.py`. Synthetic controls reverse topic responses by occasion and by date. Tests cover covariance, partial pooling, future uncertainty, unchanged predictions under equivalent weights, refusal of overlapping histories, query order and independence from answer columns. These checks do not establish empirical performance. No held-out run is authorized by this interface.
