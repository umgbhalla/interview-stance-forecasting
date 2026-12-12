# Ben Affleck TRAIN turn extraction, DEV

**Hold scaling.** No candidate reaches 90% precision and 70% recall on every sign. Only the independent Opus coder reaches the in-turn recall bar on all signs. It has 15 unmatched outputs among 39. The one neutral reference makes that class especially uncertain. Gold is a blind Opus proxy. Agreement with a coder from the same model family may overstate agreement with humans.

## Design

Board #5031 froze [the passage split](../configs/audits/gold100-split.csv) before prompt development or calls. SHA256 is `e2423bccd6b06b569b778cfa8a8fb0b96ea2465f0df03b6ae37aa897f5a6bb0d`. Sort by SHA256 of `dp-labels-20261212|source_id` within passages with a zero sign and all remaining passages. Assign the first half of each to DEV. This puts one neutral passage in each half. All grades on a passage stay together. Episodes may span halves. TEST has no predictions or scores. Neither half contains held-out episodes.

The API prompt uses one whole host question and answer with config-based name masking, R6-R10 instructions and bank code labels. The independent blind Opus agent (#5042) read the original DEV pairs and full rules and bank. The comparison includes differences in inputs and instructions. Each coder returned all 50 passage keys. No short turns were skipped.

Review target and evaluative dimension together, one to one within the same turn. Ignore sign and topic in matching. For a split claim, count only one corresponding prediction and charge the others as extras. Require overlapping evidence after collapsing whitespace. Locate candidate quotes case-insensitively (one Haiku initial capital differs). A different actor with the same quote fails. The comparison of writing and directing with acting matches the same dimension even if a coder reverses the target and sign. Both API coders quote a disjoint part of the script discussion. All three quote a different clause about Afghanistan. These otherwise corresponding claims count as extras and misses. Even crediting those pairs could not bring any coder to 90% precision on all signs.

## Results

Rows below are gold negative, neutral, positive and unmatched outputs. Within each cell, columns are predicted negative, neutral, positive and missed. Full DEV retains three gold quotes outside the provided answers as misses. No grade was rewritten.

| Coder | Scope | Negative | Neutral | Positive | Extra |
|---|---|---|---|---|---|
| Sonnet 5.5 | In turn | 5 0 0 10 | 0 0 0 1 | 1 0 3 7 | 2 0 5 0 |
| Sonnet 5.5 | Full | 5 0 0 11 | 0 0 0 1 | 1 0 3 9 | 2 0 5 0 |
| Haiku 5.5 | In turn | 6 0 0 9 | 0 0 0 1 | 1 0 4 6 | 2 0 4 0 |
| Haiku 5.5 | Full | 6 0 0 10 | 0 0 0 1 | 1 0 4 8 | 2 0 4 0 |
| Opus | In turn | 12 1 1 1 | 0 1 0 0 | 1 0 8 2 | 5 2 8 0 |
| Opus | Full | 12 1 1 2 | 0 1 0 0 | 1 0 8 4 | 5 2 8 0 |

Percentages follow negative / neutral / positive order. A dash means no predictions.

| Coder | Precision | Recall in turn | Recall full |
|---|---|---|---|
| Sonnet | 62.5 / - / 37.5 | 33.3 / 0 / 27.3 | 31.3 / 0 / 23.1 |
| Haiku | 66.7 / - / 50.0 | 40.0 / 0 / 36.4 | 37.5 / 0 / 30.8 |
| Opus | 66.7 / 25 / 47.1 | 80.0 / 100 / 72.7 | 75.0 / 100 / 61.5 |

## Reproduction

Use the private files pinned in `decode_predict.gold_dev` from the repository root. Run `python -m decode_predict.gold_dev` to regenerate the manifest. Run `python -m decode_predict.turn_score` offline with the original sonnet.json, haiku.json and opus.json under runs/turn-dev. It verifies their hashes before applying the reviewed zero-based pairs in frozen CSV order and reproduces [the scores](../reports/turn-dev.json). Keep raw responses private. The API runner `python -m decode_predict.transform.turn` uses the shared DP_LLM_CACHE and four workers. Cache misses make paid calls. Changed responses require fresh review. The separate [topic inventory](topic-confidence.md) still describes R6.
