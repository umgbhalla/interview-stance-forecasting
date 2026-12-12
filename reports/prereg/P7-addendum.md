# Ben Affleck · M2 addendum to #5309

Owner amendment #5343, 2026-12-12. This applies only if pushed before
the sealed label freeze and confirmed by the orchestrator before any
label join. Otherwise P7 stays TRAIN-only and the original decision
rule stands. No terminal files were opened on this lane.

## Third model

M0 and M1 remain exactly as registered in 38143dbc. No changes to
their weights, cohorts, forecasts, endpoints, clustering or windows.
M2 is **P7a**, the arithmetic mean of five LightGBM 4.7.0 negative
probabilities. All-TRAIN selection chose depth 3, rate 0.03 and eight
trees after early stopping. Use seeds 11, 23, 37, 53 and 71. No further
training decisions are permitted. P7b remains a TRAIN diagnostic.

The grid was pushed at 8d99b1b0f124df492839b1f8b357953db7d7d332
before fitting. Use configs/paths/p7.json and src/decode_predict/p7.py
with the original inputs in train-fit.json. The incorporated [M2
receipt](m2-fit.json) pins their SHA256 digests, the original receipt,
the fitted preprocessing state and each serialized booster. Rebuild
only from the named TRAIN files and verify all digests before use.
The registered base is the #5307 updated full cohort, 654 signs on
336 questions and 41 appearances. The five-seed mean with minimum
question-weighted inner log loss wins. Ties follow grid order.
All three expanding inner windows use separate prefix transformations.
Median best iteration across seeds and windows fixes refit length.
The P7 outer results were not inspected before this registration.

Use only the original pairing and feature inputs plus the registered
BGE-small-en-v1.5 assets (revision
5c38ec7c405ec4b44b94cc5a9bb96e735b38267a, tokenizer.json and
onnx/model.onnx). Apply the same offline encoder to original host
wording. The question projection, standardization and one-hot categories
are frozen on distinct TRAIN questions. Prefix rates use strictly
earlier dates and one vote per question with half a count per sign.
No W_A or W_B history updates. Unknown topics fall back to the overall
rate and zero prior count. No outcome or verifier fields enter a query.

## Paired decision

One look. Keep the original question-weighted negative log loss and
paired 95% appearance intervals, secondary Brier and ECE, per-window
and pooled. Only the two pooled differences M1 minus M0 and M2 minus M0
enter the family. Use identical appearance draws for both differences
(1,000 draws, seed 0). For each difference let L and U count bootstrap
differences at or below and at or above zero. The two-sided bootstrap
tail probability is min(1, 2 × (1 + min(L,U)) / 1001).

Apply Holm at family level 0.05. Sort probabilities ascending, M1 first
on ties. Reject the first only at p ≤ 0.025. Only if it passes, test
the second at p ≤ 0.05. A challenger is better only with Holm rejection
and its unadjusted 95% paired interval wholly below zero. An unavailable
comparison cannot qualify. Use p = 1 for it and keep the two-test family.
There is no M1 versus M2 test, interim decision or retuning.
