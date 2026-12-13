---
license: cc-by-4.0
language:
- en
tags:
- tabular
- research
- stance-detection
---

# Decode Predict | Ben Affleck stance study

This release contains TRAIN labels and the frozen numeric state of a statistical model of one person's public answers. P3 estimates the probability that an eligible, on-target stance will be negative given the host's topic and the occasion. It conditions on a stance being present. It cannot tell whether the person will answer, what words they will use or what they privately believe.

Use the release to study annotation reliability and topic coverage. Avoid personal assessments, individual decisions or treating inferred labels as quotations. The study does not establish performance for other speakers.

## Files and scope

- `labels-train.csv` contains 670 eligible TRAIN stances from 347 questions, 361 turns and 43 appearances, dated 1997-11-01 through 2024-11-13. The registered analysis used 654 stances from 336 questions and 41 appearances after its additional host and cohort checks. The public table is the earlier eligibility stage.
- `p3-fit-receipt.json` records 84 fitted cells and the SHA256 digests of five arrays. The receipt alone cannot generate predictions.
- `p3-state.json` contains the recovered TRAIN state. The ordered cells identify parent topic, leaf topic and occasion. The arrays `mass` and `outcomes` give each cell's total question weight and weighted negative fraction. The fitted arrays `alpha` and `system` use that same order. The last TRAIN date is 2024-11-13. All four array digests and the kernel reconstructed from the ordered cells match the original registration. The full file hash also pins the cell names, which the original array digests alone cannot authenticate.
- `code-refs.json` identifies the source revision, registration, relevant files and input hashes. Full reproduction requires additional private inputs including occasion and screening tables.
- `SHA256SUMS` covers the five other files. The release excludes transcripts, evidence spans, claims, individual verifier votes, predictions and held-out rows.

Each CSV row has a unique `stance_id`. The `source_id` identifies an answer turn. Group by `question_id` for question weights and `appearance_id` for deduplicated appearances. `episode_id` identifies the original episode and `date` is ISO 8601. Keep IDs as strings. The `sign` values -1, 0 and 1 denote negative, neutral and positive respectively. TRAIN contains 224 negative, 15 neutral and 431 positive labels. `answer_topic_code` describes the labelled stance and is outcome-side information. `host_topic_code` and `host_parent_code` come from host-only coding. Codes use the bank pinned in the code references.

## Transformation and prediction

Language models were used only for data transformation. An Opus 5.5 coder extracted stance proposals. Three blind Sonnet 5.5 verifiers voted on each. At least two yes votes retained a proposal, and at least two matching yes-vote signs resolved its sign. Three yes votes count as strong and two as weak. The eligibility screen removes unresolved, off-target, X-prefixed and N01 answer labels. Some verifier outputs were byte-identical. File hashes alone cannot establish independent runs.

Separate Opus and Sonnet coders saw the host question and up to two prior host turns. A blind Opus resolver handled disagreements. The coders agreed on 277/347 parents and 232/347 exact codes. The registered analysis maps host X and N codes to missing. Answer text, answer topics, verifier votes and language model forecasts are excluded from predictors.

P3 is a partially pooled logistic model with effects for topic parent, nested leaf, occasion and their topic-by-occasion interactions. Each represented question has unit total weight across its eligible stances. The fit uses a Laplace approximation and 24-point Gauss-Hermite integration. Both evaluation windows used the same frozen TRAIN fit.

## Validation and limitations

On 50 reserved TRAIN turns, the labeller retained 122 of 127 proposals. Against a blind five-coder panel, sign agreed on 116/118 matched stances. Passage-level presence agreement was 48/50 (Cohen's kappa 0.8645). Negative precision was 38/41 and recall 38/45. Neutral precision and recall were each 2/4. Positive precision was 76/77 and recall 76/89. These comparisons use a model-based reference. They cannot detect stances missed by every coder. Span matching can conflate targets or split paraphrases. Reported speech, irony, ambiguous attribution and short replies are recurrent failure modes. The validation sample excluded unverified captions and legacy turns.

The registered evaluation covered 90 questions from eight appearances. Pooled question-weighted log loss was 0.5811 for P3 and 0.6044 for the constant one-third baseline. The paired difference was -0.0233 with a 95% appearance-bootstrap interval of [-0.0929, -0.0031]. Lower is better. The interval cleared the registered threshold narrowly. Calibration error was higher for P3 (0.092 versus 0.046). This measure alone does not establish the direction of the error.

Only 10 of 31 registered sources yielded pairs. Eight appearances contributed eligible questions and the first window contained only four questions. A bootstrap over eight appearances is coarse. Entertainment and podcast appearances dominate the evaluation. Results may not transfer to hearings or other settings. Some source captions remain unverified.

## Licence

This release is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The licence does not cover the underlying interviews or transcripts.
