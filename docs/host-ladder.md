# C9 host ladder on frozen TRAIN questions

[Full #4756 results and risk–coverage charts](../reports/host-ladder/README.md)

For the #4756 comparison use the original registration, prediction CSVs,
screened tables and local TabPFN v2 checkpoint. From the cowtree run

```sh
export HF_HUB_OFFLINE=1 TABPFN_DISABLE_TELEMETRY=1
uv run --offline --locked --all-extras python scripts/host-ladder.py \
  --inputs ~/projects/decode-predict/decode-predict/data/raw/ben-affleck/host_inputs.parquet
```

The replay checks input hashes, audit exclusions and the original three
forecast series. It writes to `runs/host-ladder`. For a fresh screened
TRAIN dataset use `dp host-report --subject configs/ben-affleck.yaml --checkpoint PATH`.
Per track, inspect `rule-paths.txt` or `rule-paths.csv`, joined by fold,
model and question ID. Each record in `predictions.csv` also carries its path.
No raw answers or historical LLM guesses enter the predictors.

## Outer CV

Each track uses three expanding date blocks. The publisher blocks contain
16, 14 and 15 questions in six episodes. Inclusive blocks contain 17, 18
and 19 in fifteen episodes. A question shares one unit of mass across its
labels. The same validation rows and 1,000 whole-episode draws (seed 0)
apply to all models within a track. Intervals below are paired differences
in binary log loss against B6 DriftTwin. Negative favors the row. Brier
scores also use P(negative). Macro-F1 scores all three signs and counts
abstentions as errors. The registered procedure selected DriftTwin in
every fold. The expanded comparisons are exploratory, with provisional
labels, few clusters, overlapping training windows and no multiplicity
correction. B2 has zero coverage, so the full B1–B3 floor remains unmeasured. No held-out use.

### Publisher

Rung | Model | Log loss | Δ [95% CI] | Brier | Sign F1 | Coverage | AURC
---|---|---:|---:|---:|---:|---:|---:
B0 | Uniform sign | 0.550 | +0.013 [-0.034, +0.037] | 0.180 | 0.236 | 100.0% | 0.559
B0 | Train prior | 0.518 | -0.019 [-0.046, +0.019] | 0.167 | 0.283 | 100.0% | 0.305
B0 | Population (no eligible distribution) | — | — | — | — | — | —
B1 | Persistence | 0.829 | +0.292 [+0.040, +0.656] | 0.200 | 0.385 | 100.0% | 0.219
B1 | Long-run mean | 0.518 | -0.019 [-0.046, +0.019] | 0.167 | 0.283 | 100.0% | 0.305
B2 | Democratic platform (0/45) | — | — | — | — | 0.0% | —
B3 | Question kNN | 0.438 | -0.099 [-0.188, -0.051] | 0.139 | 0.393 | 100.0% | 0.125
B4 | FFT | 0.535 | -0.002 [-0.074, +0.094] | 0.171 | 0.283 | 100.0% | 0.192
B4 | CORELS | 0.539 | +0.002 [-0.017, +0.033] | 0.177 | 0.278 | 100.0% | 0.287
B4 | GOSDT | 0.519 | -0.018 [-0.045, +0.018] | 0.167 | 0.283 | 100.0% | 0.305
B4 | RuleFit | 0.756 | +0.219 [+0.092, +0.314] | 0.247 | 0.265 | 100.0% | 0.503
B5 | RF | 0.536 | -0.001 [-0.036, +0.060] | 0.179 | 0.280 | 100.0% | 0.193
B5 | GBT | 0.942 | +0.405 [+0.273, +0.539] | 0.261 | 0.444 | 100.0% | 0.323
B5 | TabPFN | 0.526 | -0.011 [-0.035, +0.019] | 0.170 | 0.283 | 100.0% | 0.342
B6 | DriftTwin | 0.537 | +0.000 [+0.000, +0.000] | 0.175 | 0.283 | 100.0% | 0.277
B6 prototype | HierarchicalNegativity | 0.590 | +0.053 [-0.064, +0.156] | 0.203 | 0.259 | 100.0% | 0.354
Primary | L2 logistic | 0.513 | -0.024 [-0.056, +0.002] | 0.166 | 0.105 | 97.8% | 0.843
Primary | Own-history ridge | 0.638 | +0.101 [-0.023, +0.257] | 0.178 | 0.283 | 100.0% | 0.196
B6 | Selected policy | 0.537 | +0.000 [+0.000, +0.000] | 0.175 | 0.283 | 100.0% | 0.277

### Inclusive

Rung | Model | Log loss | Δ [95% CI] | Brier | Sign F1 | Coverage | AURC
---|---|---:|---:|---:|---:|---:|---:
B0 | Uniform sign | 0.539 | +0.013 [-0.086, +0.075] | 0.175 | 0.249 | 100.0% | 0.627
B0 | Train prior | 0.503 | -0.023 [-0.052, -0.004] | 0.160 | 0.284 | 100.0% | 0.302
B0 | Population (no eligible distribution) | — | — | — | — | — | —
B1 | Persistence | 0.756 | +0.231 [-0.011, +0.481] | 0.190 | 0.456 | 100.0% | 0.230
B1 | Long-run mean | 0.503 | -0.023 [-0.052, -0.004] | 0.160 | 0.284 | 100.0% | 0.302
B2 | Democratic platform (0/54) | — | — | — | — | 0.0% | —
B3 | Question kNN | 0.472 | -0.054 [-0.179, +0.051] | 0.150 | 0.337 | 100.0% | 0.179
B4 | FFT | 0.532 | +0.006 [-0.071, +0.091] | 0.167 | 0.284 | 100.0% | 0.286
B4 | CORELS | 0.512 | -0.013 [-0.058, +0.022] | 0.165 | 0.280 | 100.0% | 0.221
B4 | GOSDT | 0.503 | -0.023 [-0.053, -0.004] | 0.160 | 0.284 | 100.0% | 0.302
B4 | RuleFit | 0.682 | +0.157 [-0.014, +0.285] | 0.221 | 0.316 | 100.0% | 0.428
B5 | RF | 0.515 | -0.011 [-0.138, +0.067] | 0.168 | 0.267 | 100.0% | 0.207
B5 | GBT | 1.034 | +0.509 [+0.246, +0.868] | 0.257 | 0.271 | 100.0% | 0.687
B5 | TabPFN | 0.516 | -0.010 [-0.059, +0.017] | 0.165 | 0.284 | 100.0% | 0.354
B6 | DriftTwin | 0.526 | +0.000 [+0.000, +0.000] | 0.168 | 0.264 | 70.4% | 0.198
B6 prototype | HierarchicalNegativity | 0.582 | +0.056 [-0.098, +0.153] | 0.198 | 0.331 | 100.0% | 0.418
Primary | L2 logistic | 0.505 | -0.021 [-0.067, +0.010] | 0.161 | 0.109 | 98.1% | 0.800
Primary | Own-history ridge | 0.702 | +0.176 [+0.065, +0.368] | 0.185 | 0.280 | 100.0% | 0.249
B6 | Selected policy | 0.526 | +0.000 [+0.000, +0.000] | 0.168 | 0.264 | 70.4% | 0.198

## B0 and B2 on Ben Affleck's training episodes

B0 chance assigns one third to each sign. SHA-256 of `B0:{question_id}`
breaks ties reproducibly for hard calls, with equal odds for each
nonzero magnitude. The training prior uses unsmoothed sign shares in
each fit prefix. Each question contributes one vote divided among its
labels. The modal sign and its most frequent magnitude give the hard call.
Here the B1 probability floor never binds, so B0 train prior and B1
long-run mean coincide. Count this as one result when interpreting the ladder.

For B0, left join the output of `item_links.population_links(accepted)`
on `question_id` (many to one). Keep unmatched questions. With `item_id`,
`anchor_match` and `polarity` present, `floor_cv` and `write_track` use
`seed_priors()` automatically. An explicit `priors={item_id: [Population(...)]}`
overrides the defaults. Use the latest release available by the fit cutoff.
Polarity −1 reverses negative and positive shares. Only a verified
`same_item` link to the survey wording qualifies. The six `same_construct`
examples in the [pairing spec](../research/qa_pairing_spec.md) remain
ineligible even when the corresponding survey has a published prior.
The frozen #4756 rows have no accepted item links.

The [GSS 2002 codebook](https://web.pdx.edu/~stipakb/download/Data/gss2002codebook.html)
gives the following unweighted counts after excluding nonresponses.
The [SDA archive](https://isacases.berkeley.edu/news.htm) reports availability
in September 2003. Use September 30 as a conservative cutoff for that month.

Item | Variable | Positive framing | Negative | Middle | Positive
---|---|---|---:|---:|---:
aid | NATAID | Too little foreign aid | 860 | 365 | 88
military | CONARMY | High military confidence | 63 | 343 | 492
press | CONPRESS | High press confidence | 382 | 425 | 92
permit | GUNLAW | Favor permit requirement | 179 | 0 | 737
tax | TAX | Income tax too high | 9 | 345 | 546
ideology | POLVIEWS | Conservative | 349 | 522 | 460

POLVIEWS groups levels 1–3, 4 and 5–7. For entertainment, the
[Pew November 23, 2015 topline, Q.B4 k.F2, p. 147](https://assets.pewresearch.org/wp-content/uploads/sites/5/2015/11/11-23-2015-Governance-release.pdf#page=147)
reports 56% negative, 9% mixed or neither, 32% positive and 3% unknown
or refused. Divide the first three by 97. The two ANES items and GSS
MARHOMO still require verified distributions and availability dates.

Ben Affleck [declared his Democratic affiliation to Larry King on March 16, 2004](https://transcripts.cnn.com/show/lkl/date/2004-03-16/segment/00).
The [codebook](../src/decode_predict/floor.py) pairs each directed policy
target with a sign and text locator under its dated platform. The first
prefix uses the [2004 platform](https://www.presidency.ucsb.edu/documents/2004-democratic-party-platform).
The two later prefixes use the [2012 platform](https://www.presidency.ucsb.edu/documents/2012-democratic-party-platform).
Only these two editions are coded. Outside their terms B2 abstains.

For bank inputs, `topic_code` overrides the legacy topic. B2 requires
the coded P leaf or its P parent and a directed proposition in host
`target_text` (or `target` for older inputs). E, S, A and other non-policy
codes always abstain, even if the target text matches. B0 can still use
an exact survey link in any domain. The frozen replay uses its original
topic vocabulary when `topic_code` is absent.

The host topic and target must match an explicit proposition after case
and whitespace normalization. For example, the 2012 platform supports
ending the Iraq war. A reference to Iraq alone does not establish this
proposition. No validation question carried one of the six policy topic
tags. Political leadership, a country or an unspecified request to Congress
does not identify a platform action. No answer text supplies the missing action.

Inspect `camp-line.csv` and, if enabled, `population.csv` by source ID.
B2 represents the platform position as a point mass at −1 or +1. It has
no calibrated uncertainty. Abstentions carry sign 3, a reason and blank
probabilities and stance. External scores use covered questions only,
with the same 1e-15 log-loss clip. They do not enter paired comparisons,
selection or the risk rankings. Dashes indicate unavailable estimates.

## Estimators

- B1 persistence uses the last available topic date, averaging multiple
  questions tied on that date. New topics fall back to the person's
  prefix mean. Long-run mean averages the person's sign proportions.
- B3 retrieves the five nearest earlier questions using frozen embeddings.
- History features are negative and neutral shares on the last topic date,
  all prior topic questions and all prior questions, plus topic count and
  days since the latest topic date. Cold starts have zero count and age,
  global rates for unknown topics and uniform rates before any history.
  All history is strictly earlier, excluding the same episode.
- Own-history ridge fits the three question-level sign shares using just
  those standardized history features, with fixed alpha 1. This is a
  single-person adaptation. L2 logistic retains its nested selection.
- B4 and B5 also receive host question length and the controversy tag.
  B4 predicts whether a majority of the question's labels are negative.
  FFT uses at most three cues. CORELS uses single predicates and GOSDT
  has depth budget three. Both use prefix quartile predicates. RuleFit
  prints its intercept, scaled linear contributions and active terms.
  Each path is checked against the fitted binary decision. Turn each vote
  into a sign distribution using fractional prefix counts for that vote
  with half a count per sign. These are in-sample counts within the fit
  prefix. GOSDT returned a root leaf on the publisher folds.
- B5 fits one modal sign per question, breaking ties toward the lower
  sign. For B1, ridge and B5, floor each output at 0.01 then normalize.
  The largest probability gives the forced sign. New comparisons use the
  more frequent prefix magnitude within the chosen sign for secondary
  ordinal scoring.
- B6 includes both the decayed DriftTwin reference and the exploratory
  annual random-walk hierarchical model. The owner changed the rung
  label after #4756. Forecasts and selection remain frozen.
