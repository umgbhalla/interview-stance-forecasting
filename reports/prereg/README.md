# Ben Affleck · terminal evaluation pre-registration

Frozen 2026-12-12 under decision #5309 before any terminal outcomes,
questions or transcript rows were accessed on this lane. This document
records a single future evaluation. It grants no permission to open either
window. The owner hand-check and release gates still apply.

## Models

The target is P(negative | an eligible on-target stance exists) for one
known person's response to a new host question. There are two models.

- **M0, primary.** The original three-window expanding inner CV and
  appearance-bootstrap 1-SE rule on all TRAIN selected **P0.uniform**.
  Predict 1/3 for every question. The other choices and stack weights
  in the receipt describe the selection procedure only.
- **M1, sole challenger.** Use P3 from commit
  `b8c9900d76cd8816e94499fc1e2004388f11bc7b`, the full updated cohort
  in #5307. The weighted Bernoulli logit has Gaussian effects with SDs
  1.5 global, 0.75 parent, 0.5 nested leaf, 0.5 occasion, 0.5 parent by
  occasion and 0.35 leaf by occasion. Root codes have no extra leaf.
  P3 has a single fixed configuration. Fit by Laplace approximation
  and integrate with 24-node Gauss-Hermite quadrature. The refit produced
  84 distinct latent cells.

Both fits use all 654 retained TRAIN stances on 336 questions in 41
deduplicated appearances through 2024-11-13. Use the same frozen parameters
in both windows. No updating from W_A, alternative challenger, new feature,
threshold search or model selection after opening. P3 was chosen after
examining TRAIN results. Its pooled TRAIN loss was lowest, with individual
windows led by persistence, P3, kNN and P3 respectively. Those observations
are exploratory. Later topic-resolution variants do not define the fit.

## Inputs and blinding

[train-fit.json](train-fit.json) is part of the registration. It pins the
base commit, model and selection code, lockfile, configurations, host topic
bank, final host codes, labels, TRAIN rows, both occasion tables and P3
posterior state with SHA256. The private input releases are labels-v1
67f012ed, host topics c70bbe17 and occasion crosswalk 211914a3.
Use freeze-01 registry
`105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03`.

| Window | Inclusive dates | Registered sources |
|---|---|---:|
| W_A | 2025-04-17 through 2025-12-31 | 8 |
| W_B | 2026-01-01 onward within freeze-01 | 23 |

Count an appearance once, canonicalizing duplicate sources before scoring.
The original #4530 IDs are a subset. Do not add them again. Source counts
are metadata. Linked question and turn counts were unknown at registration.

Use the frozen V1 protocol. Opus extracts proposals, three blind Sonnet
votes determine presence by at least two yes votes, and a majority among
yes votes determines sign. Include strong and weak resolved, on-target
model-eligible stances. Exclude rejected, unresolved, off-target and
ineligible X*/N01 answer codes. Missing signs never become neutral.
Deduplicate proposal IDs. Freeze the pairing, coverage ledger and label
and feature hashes before the single scoring invocation.

Host coding uses question text and up to two preceding host turns only.
Use separate Opus and Sonnet coders and a blind Opus resolver on leaf
disagreements. Derive parent from the bank or use the root code itself.
Use the #5307 host screen and missing-code convention, with excluded
sensitive material outside scope and unresolved N topics mapped to missing.
Join occasion by appearance and date, with the episode crosswalk checked
first. P3 receives host codes and pre-answer occasion only. Neither model
uses answer topics, vote strength, answer text, engine or LLM guesses.
LLMs transform source material only. Scoring is deterministic code.

## One evaluation and one decision

For each eligible question, issue one forecast from each model before
joining outcomes. For a question with m retained stances give each weight
1/m. Let y equal one for sign −1 and zero for signs 0 and +1. Use the
same questions for both models. Check finite probabilities, unique keys,
window membership and complete alignment before calculating any score.
Report missing evidence and exclusion counts. No silent row dropping.

The primary score is the question-weighted mean negative log likelihood
in natural units, flooring the realized class probability at 1e-15.
Report W_A, W_B and both pooled from the underlying rows. The pooled
comparison is the single decision. Window estimates are descriptive.
Secondary metrics are weighted mean squared probability error (Brier)
and ten equal-width bin ECE, including 1 in the last bin.

Compute Δ = log loss(M1) − log loss(M0). For each report resample whole
canonical appearances with replacement, retaining all questions and
stances in each draw. Use the same multiplicities for both models,
recompute normalized question-weighted means and take the 2.5th and
97.5th percentiles of 1,000 draws using score.cluster_weights, seed 0.
For pooled results draw from all unique appearances jointly. With fewer
than two contributing appearances, report the interval as unavailable.

**Report M1 as better only if the pooled paired 95% interval lies strictly
below zero.** An interval touching or spanning zero, or an unavailable
interval, gives no demonstrated superiority. An interval wholly above
zero favors M0. Secondary scores and individual windows cannot override
the decision. Report both windows and the pool together, once. No reruns.

## Reproduce the TRAIN receipt only

From the repository root, use the registered environment and private
TRAIN inputs. The wrapper inserts a synthetic out-of-sample query solely
to exercise the original nested selection code with all TRAIN rows in
the prefix. Its label never enters the fit. The wrapper captures the
unchanged P3 solver outputs and checks its forecast against the original
path. No terminal files are arguments.

```sh
snapshot=$(mktemp -d runs/prereg.XXXXXX)
git archive b8c9900d76cd8816e94499fc1e2004388f11bc7b src/decode_predict | tar -x -C "$snapshot"
HF_HUB_OFFLINE=1 PYTHONPATH="$snapshot/src" .venv/bin/python reports/prereg/refit.py \
  --scale "$TRAIN_SCALE" --folder "$TRAIN_OCCASION_DIR" --topics "$TRAIN_FINAL_JSON" \
  > "$snapshot/train-fit.json"
cmp reports/prereg/train-fit.json "$snapshot/train-fit.json"
```
