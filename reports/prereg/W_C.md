# Ben Affleck · prospective confirmation W_C

Registered 2026-12-12 under #5520 before W_C collection and before the framing comparison. The earlier W_A and W_B evaluations are closed.

## Accrual and lock

Include all Ben Affleck interviews dated strictly after 2026-12-12, starting 2026-12-13. Use the original public source, attribution, pairing, appearance deduplication, screening and blind V1 label rules in [the original protocol](README.md). Record every source and exclusion reason. Use first interview dates, excluding reposts of earlier appearances. Count each canonical question once across sources. Include strong and weak eligible on-target resolved stances. Freeze at the first complete interview date reaching **at least 60 distinct eligible questions**, including every qualifying appearance on that date. Determine eligibility and the stopping count without model scores. Below 60, publish coverage only. No interim scoring, extension based on results or repeat looks.

Lock the registry, blind question-only topics, pre-answer occasions, labels, code and hashes before the single authorized comparison. Preserve the original hand-check and owner gates. This document authorizes no ingestion or scoring.

## Primary confirmation

M1 is the frozen 84-cell P3 posterior in [p3-state.json](../terminal/p3-state.json), SHA256 `11d0e64e7b0e0035b67dca5bc5ca6dd5a7046ca9c2ff05f5ea5b93c248b4d2b7`. M0 is uniform P(negative) = 1/3. Use the original [TRAIN receipt](train-fit.json), SHA256 `d3fd3ad010d1d5d2590441d477cdc57d9ee696631b1880be68a87497ea0aa626`. Neither model updates. Freeze host topic and occasion before seeing outcomes. Use the original missing-topic mapping.

Estimate P(negative given an eligible on-target stance). Average Bernoulli log loss across stances within each question, then equally across questions. Confirm only if the paired 95% percentile interval for M1 minus M0 lies wholly below zero. Use the original 1,000 whole-appearance bootstrap draws with seed 0 and identical draws for both models. With fewer than two appearances report descriptive scores only. Report counts, exclusions, Brier and ten-bin ECE. No threshold or calibration changes.

## Conditional secondary

Before W_C ingest, select once on the original #5307 TRAIN cohort. Compare P3, P11, P12 in that order on pooled question-weighted out-of-fold loss from expanding 2011, 2013, 2016 and 2019 origins. Use the original paths._pick at 87a86c9, taking the first within one appearance-bootstrap standard error of the minimum. P3 first means no secondary unless framing clears that margin. P11 precedes P12 for simplicity. Record the decision and any winning full-TRAIN state digest in a separate immutable receipt before W_C collection. No other candidate may enter.

P11 adds independent zero-centred Gaussian-regularised categorical coefficients (SD 0.5 per level) for invites, tone and question type to P3. No interactions or other changes. P12 adds only these indicators to P10, retaining its nested grid, prefix features and five seeds. Use blind host-only Opus and Sonnet coding with disagreement resolution. Report the full TRAIN P11 negative versus positive invitation log-odds contrast and odds ratio, plus the standardized probability difference holding other fields fixed over distinct TRAIN questions. These are associations.

If qualified, compare the frozen secondary against P3 on the same questions with the same paired interval. Treat this as secondary evidence only, with no effect on the primary decision. No selection, refit or adaptation on W_A, W_B or W_C.
