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

## Model and selection

Run `uv run --locked --extra tabular python scripts/host-primary.py` at the
repository root. Supply `--inputs` for a different local host_inputs.parquet,
`--tables` for the subject directory with manifest, splits, labels,
host_features.parquet and audit-design-train-host-v1.csv, and `--audit`
for the scope config. The script reads existing tables only. No provider,
prompt execution, LLM cache or held-out text is required.

Publisher-labelled episodes are primary. Inclusive results are sensitivity
checks only. Three inner expanding windows with at least two warmup dates
choose a model in each outer prefix. Fit one L2 multinomial logistic model
per C in 0.01, 0.1 and 1.0. Use half an observation per sign at the origin
to avoid zero probabilities in sparse prefixes. Numeric features are drift,
topic and target-type negative shares shrunk toward drift by five questions,
the fraction negative among the five nearest strictly earlier BGE host
questions (drift when empty), log word count and controversy. Standardize
on distinct training questions. One-hot encode only target type, relationship,
framing and format from the question. Unknown categories have zero entries.
Earlier stances supply training outcomes, never future input columns.

Rank by pooled inner P(negative) log loss. Bootstrap that loss by episode.
Take the simplest candidate within one bootstrap standard error of the
minimum, ordered drift first, then C ascending. Repeat among logistic
models alone for a challenger. Refit the selection procedure on all training
episodes for the final artifact. Outer scores assess this procedure and
do not choose the final model.

Choose the negative threshold by inner question-weighted binary balanced
accuracy over 0.10 to 0.50 in steps of 0.05, preferring higher thresholds
on ties. Use 0.50 if an inner validation class is absent. Below threshold,
choose the more probable nonnegative sign. Resolve intensity from earlier
drift rates conditional on the chosen sign. For selective predictions set
tau to the confidence of the last question in the top 80% of inner
out-of-fold max probabilities, rounding the count up and accepting ties.
Code 3 records abstention. Never adjust tau to outer labels or coverage.
Realized coverage varies. The matched-coverage diagnostic ranks pooled
outer confidence, breaks ties by question ID and retains the nearest whole
number to 80%. It does not affect model selection or the frozen policy.

`runs/host-primary/registration.json` binds input, code, transformation
prompt and fitted artifact hashes. The prompt hash covers the five current
literal templates. Source files and configuration bind their schemas.
Each track includes the selected model and logistic challenger, per-source
predictions and losses, inner selection scores, paired metrics, leave-one-
episode-out sensitivity and matched-coverage results. The fitted objects
are private local artifacts. Do not publish them or load untrusted joblib
files. The human audit and source review remain separate prerequisites.

## Host-only features and comparison

Use the reviewed masked host input under `data/raw/<subject>/host_inputs.parquet`.
The Ben Affleck config pins the file in #4681. If the review changes, regenerate
and review the questions before changing the pin. Reuse the frozen split,
manifest, host labels and inclusion list from the same review.

```sh
uv sync --locked --all-extras
uv run --locked --all-extras dp host-features --subject configs/ben-affleck.yaml
uv run --locked --all-extras dp host-report --subject configs/ben-affleck.yaml
```

Only the first command after sync can issue paid model requests. It reuses the
transformation cache. Its input schema excludes answer text, quotes, labels
and answer rewrites. The tagger and BGE receive only the masked question.
The inclusion join reads only source IDs from the audit design. Question order
and topic labels are not included in the tag prompt. Inspect
`host_feature_receipts.csv` for the request key per question.
The format is inferred from the host wording and may be unknown.
Relationship means a public professional or institutional connection.
The derived table contains one row per question and no transcript text.

The report runs offline. See `runs/host-report/README.md`. In each outer
window, `neighbors.csv` records exact BGE cosine, rank, both dates and
episode IDs, and prior negativity. A distinct earlier question contributes
one vote, split evenly among its linked stance labels. The raw feature is
the mean negative share over at most five questions and is missing with no
history. The standalone B3 diagnostic smooths the five-class distribution
with 0.25 votes at each nonzero magnitude and 0.5 at zero. Forced sign
predictions use the largest summed sign probability. Tied maxima select
the lower label. This diagnostic is outside nested selection.

Use the sign table first. Read coverage alongside sign macro-F1 because
the diagnostic models issue forced forecasts. The five-class table is
secondary. Historical Sonnet references have different targets and are
excluded from every fit, selection and metric computation.
