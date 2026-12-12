# Train-only host evaluation

Use the frozen split, manifest, host inputs, host labels and the training
audit inclusion list. The unit is a distinct masked interviewer question.
The source ID list is used only for eligibility. Matching questions and
label rows must agree on episode, date and attribution. Never pass an
answer, rewritten T4 text, answer topic, audit draw or gold label to a
prediction function. The prior five-class report is historical.

Fit on an expanding prefix. Partition represented dates into warmup and
three contiguous validation windows, minimizing squared deviations from
equal question counts subject to intact dates and episodes. Require five
initial dates for nested fitting. Apply the split separately per track.
Do not rebalance using outcomes. In T2 every answer on a date sees the
same prior history for its topic. Recency uses the prediction date.

A question with k linked opinions supplies k labels at weight 1/k.
Conflicts remain visible. Drift uses one unit per episode divided among
questions, five-year exponential decay and Jeffreys sign smoothing.
Resample entire validation episodes with replacement 1,000 times
(seed 0). Each paired draw uses the same episodes and multiplicities
for every model. Also delete each scored episode in turn from the pooled
out-of-fold predictions. This sensitivity check does not refit models.

Report negative log loss, Brier and skill (one minus model loss divided
by drift loss) on every question. Sign macro-F1 averages three classes,
assigning zero to undefined class scores. Balanced accuracy averages
recall over represented signs. Abstentions count as errors. Secondary
forced predictions use five-class macro-F1, quadratic weighted kappa
and MAE. Omit undefined kappa draws and report the number used.
All comparisons use machine labels pending the hand audit.
