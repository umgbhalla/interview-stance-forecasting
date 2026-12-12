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
