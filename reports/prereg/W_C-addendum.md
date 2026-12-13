# W_C addendum · invitation and calibration

Filed 2026-12-13 under order #5702 before this lane received or accessed any W_C observations. The [original registration](W_C.md) (SHA256 `51bd93424f4626a27976abb5566440d67464ebf490fe889513c0125d4ecabbfc`) still governs accrual, eligibility, blinding and the primary comparison. The framing model selection closed with [no qualifying model](../train/framing/receipt.json). This amendment adds two separately identified secondary hypotheses after inspecting earlier aggregate results. Neither changes the P3 versus uniform decision or promotes P11/P12.

Stop on the first complete interview date with at least 60 eligible questions after 2026-12-12. No interim tests or extension for power. Freeze the inputs and pre-answer codes before unblinding. Keep the original release gates. At the single authorized look, give every question one unit split equally among its eligible stances. Negative means sign −1. Use all appearances, including those without a particular invitation level. Report question, stance and appearance counts and exclusions. No feedback from W_A, W_B or W_C updates the predictors.

## R2 · invitation association

Hypothesis: the adjusted negative-versus-positive invitation coefficient is positive. Use the same blind host-only invitation, tone and question-type vocabulary and two independent coders with a blind resolver as in TRAIN. Lock those codes before outcomes. No recoding from answers. Report missing framing separately and omit incomplete questions from R2 only.

Estimate the association once on W_C alone with the P11 statistic from commit adade38, `src/decode_predict/framing.py` SHA256 `2b3280f9d72e74871c657faaa4779113128aebdd2ea980f9b94a32ec013ddb4b`. Use the same weighted Bernoulli likelihood, P3 topic and occasion structure and additive invitation, tone and question-type coefficients with independent Gaussian SD 0.5. Compute the posterior-mode negative minus positive invitation log-odds contrast and its exponential. The outcome fit estimates a statistic only. Never route it into any forecast. Include neutral invitations in estimation. Also report the standardized probability difference averaged over the original complete W_C questions with only invitation varied. This is an association. Report overlap of negative and positive within identical topic, occasion, tone and question type. If either invitation occurs in fewer than two appearances, give descriptive support only.

## R6 · frozen recalibration

Hypothesis: calibration reduces question-weighted log loss versus unchanged P3. For each original P3 probability p use

    sigmoid(−0.2495090968970291 + 0.9168837273612723 × logit(p))

[W_C-platt.json](W_C-platt.json) SHA256 `0bd7f58ec97b29784a125007b82cf8001c33ecdb26d83490c5afb3c0044f6301` pins the implementation and [fold map](../benchmark/train-folds.csv). The map preserves #5307's original host screen before topic replacement. −1 denotes excluded, 0 warmup, 1–4 the 2011, 2013, 2016 and 2019 origins. Fit one unpenalized logistic intercept and slope to earlier-prefix predictions only (327 TRAIN stances, 149 questions, 26 appearances). No hyperparameter or method search. Reproduce with `python -m decode_predict.train_calibration PUBLIC_V2_FOLDER` on the pinned TRAIN tables. No in-sample improvement claim. Report calibrated minus original P3 log loss, Brier and ten-bin ECE. Only log loss determines the secondary outcome.

## Secondary decision rules

Use 1,000 paired whole-appearance resamples, seed 0, sorted appearance IDs and percentile limits 2.5% and 97.5%, sharing draws across both comparisons. Re-estimate R2 for each draw with appearance multiplicities, fixed priors and all levels, retaining zero-data coefficients at prior mean. Keep both R6 predictions fixed. Require at least two appearances. A failed or undefined interval leaves its test inconclusive. Bonferroni control across the two directional secondary tests uses one-sided 0.025 each. R2 requires the lower log-odds limit above zero. R6 requires the upper loss-difference limit below zero. No alpha recycling. Report both regardless of the primary outcome. Small clusters and sparse overlap limit precision.
