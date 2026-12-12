# TRAIN report for one person's answers

Use this report only with approved labels and reviewed canonical items.
The R6 extraction failed recall review and remains retired.

Run `decode_predict.ceiling_report.write_ceiling_report(rows, forecasts, output)`
once per approved track. See [the retest contract](retest.md) for required
TRAIN fields. Use the entire original sequence to reconstruct folds.
Supply explicit `mode`, `match_type` and polarity from the reviewed links.
Use `SAME_ITEM` only for verified links. Preserve the forced ordinal decision
in `pred_stance` for every abstention. Pair all models on the same outer
source IDs. Do not feed post-prediction evidence grades into a model.

- `ceiling-shares.csv` compares each model's forced sign accuracy to
  agreement on the same pairs. The reference row covers all eligible
  repeats, including warmup. Only pairs with a later outer forecast enter
  each model's comparison. Direction is aligned before scoring. If any
  model assigns different forced signs to the same item within an episode,
  exclude that cell from all model comparisons and count the exclusion.
  Zero agreement or zero matches leaves the ratio undefined.
- `variance-components.csv` gives item, episode, medium and residual
  variances and their shares. Insufficient crossing and constant signs
  have separate status values.
- `cold-start.csv` and `cold-start.png` show P(negative) log loss by
  count of prior questions in the training prefix. The two panels per
  model separate same-item history from same-topic history. The table
  keeps unresolved links separate. Missing bins remain empty.

All uncertainty intervals resample whole tours. The accuracy ratio is
unitless. Log loss stays in its original units. No empirical estimate is
available until the item and label gates pass.
