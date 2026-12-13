# R4 · Later positions on Stance Point

The person, proposition and time model scored **0.6328** in four-way log
loss, compared with **0.8372** for each person's prior and **1.3863**
for uniform. The task is conditional on a person expressing a position
that editors mapped to a known proposition. This tests the model family
on a different corpus. It does not test the frozen Affleck coefficients
or the ability to anticipate what someone will discuss.

## Results

Lower is better. Deltas subtract the baseline from the model. Intervals
are paired 95% percentile intervals from 10,000 draws of whole people
with replacement, seed 0. The pooled analysis weights each distinct
person–recording–proposition combination once. The equal-person analysis
first averages within each person, then averages the 24 person means.

| Outcome | Weighting | Uniform | Person prior | Model | Δ vs uniform [95%] | Δ vs person prior [95%] |
|---|---|---:|---:|---:|---|---|
| Four classes | Pooled | 1.3863 | 0.8372 | 0.6328 | −0.7535 [−0.8835, −0.5956] | −0.2044 [−0.2789, −0.1198] |
| Four classes | Equal person | 1.3863 | 0.9592 | 0.6878 | −0.6985 [−0.8162, −0.5773] | −0.2714 [−0.4010, −0.1580] |
| Oppose vs rest | Pooled | 0.6931 | 0.5700 | 0.4179 | −0.2752 [−0.3533, −0.1715] | −0.1520 [−0.2292, −0.0631] |
| Oppose vs rest | Equal person | 0.6931 | 0.6284 | 0.4797 | −0.2134 [−0.3066, −0.1162] | −0.1487 [−0.2221, −0.0759] |

**Post hoc check.** A prior by proposition alone scored 0.7164 pooled
and 0.7461 with equal person weights on the four-class task. The model
difference was −0.0836 [−0.1647, −0.0141] pooled and −0.0583
[−0.1480, +0.0202] with equal person weights. Proposition prevalence
explains part of the gain over the person prior. The equal-person
comparison leaves uncertainty about the extra benefit. The test does
not isolate the contribution of drift. [Aggregate scores](scores.csv)
include the binary diagnostic.

## Split and safeguards

- Starting from 1,895 position links, exclude six links for one person
  with only one distinct date. For each remaining person hold out the
  latest 20% of distinct recording dates, rounding up and keeping ties.
- Reserve every test recording across the panel. This removes another
  23 earlier links from the potential history. For each of 24 cutoffs,
  fit to all remaining links strictly before that cutoff across people.
  Require the test person to have earlier history. No within-window updates.
- The test covers 372 position links, 107 recordings, 225 weighted units
  and 25 propositions. All 25 propositions had earlier examples at their
  relevant cutoffs. Only 39 units had no prior example of that specific
  person–proposition pair.
- Divide each unit's weight equally over its position links. Compute
  weights separately inside each training prefix. An initial local check
  computed weights before the cutoff, which allowed later link counts to
  affect six prefixes. The reported run corrects this and tests the case
  of a recording with multiple dates.
- Only person, proposition and calendar year enter the model. Recording
  and statement identifiers enforce grouping and deduplication. Dates
  determine the cuts. No quotes, strength, show or speaker confidence
  enter prediction. No Affleck data enter this analysis.

## Estimator and interpretation

The P8 adaptation uses a fixed-discrimination logistic model. Independent
Gaussian priors have logit standard deviations 1.5 for the intercept,
0.75 each for person and proposition offsets, and 0.25 for annual
innovations in each person's random walk, starting at the first fit year.
Each of three sequential models uses the existing Laplace solver and
24-node Gaussian quadrature, including uncertainty in future increments.
The first estimates opposition. Among the remainder the second estimates
support. The third distinguishes mixed from neutral among the last two
classes. Multiply the conditional probabilities along each path. The
order and scales were fixed before scoring. The secondary binary target
uses the first probability directly.

Uniform assigns 1/4 or 1/2. The person prior adds half a count per
class to weighted training counts for that person. The diagnostic
applies the same smoothing by proposition. Log losses use natural logs
and a probability floor of 1e-15.

The source maps statements to propositions retrospectively. This is a
historical holdout with known item identity, unlike independently coded
host questions. Repeated speakers and propositions, shared training
histories and editorial selection limit generalization. Bootstrap
intervals describe variation across people conditional on the fits.
They omit uncertainty from refitting and from choosing a different item
bank. No conclusions about new people or unseen propositions follow.

## Attribution and replay

We used [Stance Point, Positions of influential people in AI, 2026-Q2](https://getstancepoint.com/data),
[Kaggle version 1](https://www.kaggle.com/datasets/stancepoint/stancepoint-positions/versions/1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We grouped and reweighted the dated annotations, derived the opposition
indicator and computed aggregate losses. No source rows are redistributed.

Place the original version 1 ZIP in the ignored path
`data/raw/r4/input.zip`. The SHA256 of the uncompressed CSV is
`b8a430fa1fbbd25c3b5c3c8de20bfcc660bd2e492d1d8dc03c9c9afbc8fb0ef4`.
From the project root, run `uv run --locked python -m decode_predict.stancepoint`.
The first line gives counts. Subsequent lines reproduce the score table.
