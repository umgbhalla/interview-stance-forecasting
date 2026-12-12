# Ben Affleck TRAIN measurement checks

The estimand is one known person's answer to a new question. These
diagnostics were registered in #4986. They do not authorize a held-out
run or lift the R6 recall hold. Use the approved TRAIN cohort and
deduplicated appearance IDs. The functions in `decode_predict.retest`
require an explicit train split.

## Prior coverage

`cold_start(rows, forecasts, key="topic")` reconstructs the three outer
windows using five warmup dates. Supply chronologically sorted TRAIN
rows with a stable source ID, question ID, episode ID, date, tour ID,
sign and host topic leaf. Use one track at a time. Join the registered
tour map before calling. Provide full outer forecasts with model, source,
question, episode, tour, sign, fold, fit cutoff and P(negative).

Count distinct earlier fit questions per topic or per canonical item.
No validation answer can become history in its own window. For
`key="item_id"`, only SAME_ITEM links count. An unresolved link is a
separate category. The four numeric bins cover zero, one or two, three
or four, and five or more prior questions. Report counts, question-weighted
log loss and 95% intervals from 1,000 whole-tour draws with seed 0.
Leave an interval missing for fewer than two tours.

## Retest and variance components

Use an approved canonical item table with item_id, match_type, mode,
polarity, sign, appearance_id, episode_id, date, tour_id and medium.
Use +1 for aligned and −1 for reversed item direction. Supply own-mode
responses with verified attribution. The code keeps only SAME_ITEM links,
collapses repeated consistent responses, counts conflicting item-episode
cells and excludes those cells. Reuploads sharing one appearance must be
resolved before analysis.

`retest(rows, calls)` pairs responses from different days in one tour up
to 60 days apart. It reports agreement and Cohen's kappa with tour
bootstrap intervals. Supply one out-of-fold forced sign aligned to the
canonical direction per model and later item-episode. For each model
divide accuracy by agreement on the same matched pairs. The ratio can
exceed one. Zero agreement leaves the ratio undefined. Report proper
losses separately. Do not interpret the ratio as a probability.

`variance_components(rows)` estimates nonnegative variance components
on the aligned −1, 0, +1 scale. For each pair, half the expected squared
difference is the sum of the independent random-intercept variances
for the facets that differ, plus residual variance. Fit that equation by
nonnegative least squares over pairs. This assumes additive independent
effects. It yields descriptive shares and cannot establish a causal
medium effect. Rank deficiency blocks the estimate. Constant signs have
undefined shares. Require a separate invariance check before pooling
media for interpretation.

No empirical ceiling is claimed without reviewed item links and repeat
appearances. A topic match alone cannot establish a repeated item.

## Measurement checks before pooling

Use `measurement.measurement_report(rows, forecasts, grades, output, contrasts=contrasts, calls=calls)`
on each approved TRAIN track. Supply chronological rows, complete outer
forecasts, post-prediction grades keyed by source, episode, item and tour,
and optional canonical forced calls as above. Define contrasts before
examining outcomes. For instance, compare caption excerpts to publisher
labels and junkets to talk shows using the frozen medium labels.

```python
contrasts = [
    ("attribution_method", "caption_excerpt", "publisher_label"),
    ("medium", "junket", "talk"),
]
```

The report writes five tables.

- `grades.csv` counts evidence records in the input track.
- `accuracy-ab.csv` restricts accuracy to grade A or B, sharing each
  question's weight among its remaining labels. Abstentions count as misses.
- `cold-start.csv` retains the complete validation frame, including
  contested evidence. It reports prior coverage for both topic and item.
- `retest.csv` includes verified contested evidence and reports missing
  agreement when no independent repeats qualify.
- `mode-contrasts.csv` compares verified canonical signs for the same
  item and tour across distinct appearances one to 60 days apart.
  Positive differences mean a larger share on the first side. Average
  pairs within each item and tour, then average items within tour, then
  average tours equally.

The joint statistic is the maximum absolute difference across the three
sign shares. The test assumes that the two sides are exchangeable within
an independent tour under the null. Swap all differences within each tour
together. Enumerate all swaps up to 16 tours. Above 16, use 9,999 random
swaps with seed 0 and a plus-one correction. One tour or no matches gives
no p-value. Tests are exploratory and unadjusted across contrasts.
A large p-value cannot establish equivalence or authorize pooling.
No R6 results are used for this check.
