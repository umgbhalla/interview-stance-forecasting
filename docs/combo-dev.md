# Ben Affleck TRAIN DEV, Opus and Sonnet

**Hold scaling and keep TEST sealed.** All candidates fail at least one sign. The two-pass API pipeline (d) correctly identified six negative and six positive stances without a false positive in those classes. It missed the recall requirement even before verification. API Opus proposed 18 stances across all 50 turns. It would need 14 correct negatives, one neutral and 12 correct positives to meet in-turn recall. The independent Opus agent (c) proposed 39. Its context, masking and inference setup differed from the API extractor. This comparison cannot isolate which difference caused the gap.

## Reference

Start from the [frozen passage split and original proxy](turn-dev.md). Keep the 21 overlapping agreements. The 24 disagreements comprise 15 extra predictions, six missed references and three sign differences. Three missed references have no evidence in the provided turn. Preserve them in full DEV only. In each of 21 fresh Opus 5.5 calls, supply the masked question, answer, target, quote and already counted targets. Omit coder identity, proposed signs, claims and reasons. For sign disputes use the original proxy target orientation. These are model judgments. The choice of disputes and shared model family can favor (c).

The adjudicator retained 18 proposals and rejected three. Merge the two quotes for the same Afghanistan commitment into a single contiguous span. Split two broad evidence spans to distinguish embarrassment from commercial motives and advocacy from displays of wit. This gives 38 in-turn references and 41 full. Adjudication SHA256 was frozen before the new extraction at `b588f28277e29eb9f93ca67b6a7e5411bcba629c3a0fa0594ac993cbbe8a7d3e`. No original grade was changed.

## Pipelines

- **c** uses the original independent blind Opus agent file.
- **d** uses claude-opus-5-5 on the same whole-turn prompt and topic bank as the earlier Sonnet API run. Sonnet 5.5 sees one proposal and its masked question and answer per call. It sees no extractor reasoning. Opus gets one second look at any rejection or sign change, including Sonnet's reason. Agreement to reject drops the proposal. Agreement on a corrected sign updates the sign and value. Unresolved disagreements remain in the private log with `contested=true` and receive no training label.
- **e** adds the cached Sonnet 5.5 extraction before verification. Keep Opus first and suppress a Sonnet proposal when sign and topic code agree and one normalized quote contains the other. This removes seven of 16 Sonnet proposals. Similar claims with different topic codes or disjoint evidence can survive. One-to-one scoring charges extra copies.

Both variants had five second looks. Three ended in rejection, one in a sign correction and one in a contested Afghanistan commitment. The 14 accepted outputs for d increase to 23 for e. Six outputs in e remain unmatched. In both variants the single neutral reference was recovered, but one negative was called neutral.

## Sign scores

Percentages are in negative / neutral / positive order. Require at least 90% precision and 70% recall in every class. The neutral class has only one reference.

| Coder | Precision | In-turn recall | Full DEV recall |
|---|---|---|---|
| c | 94.4 / 25 / 88.2 | 85 / 100 / 88.2 | 81.0 / 100 / 78.9 |
| d | 100 / 50 / 100 | 30 / 100 / 35.3 | 28.6 / 100 / 31.6 |
| e | 72.7 / 50 / 70 | 40 / 100 / 41.2 | 38.1 / 100 / 36.8 |

Each cell is a row in the confusion matrix. Entries are predicted negative, neutral, positive and missed. Extra outputs count against precision. Align one to one by passage, reviewed target and dimension, then require overlapping evidence as in the original report.

| Coder | Scope | Gold negative | Gold neutral | Gold positive | Extra |
|---|---|---|---|---|---|
| c | In turn | 17 1 1 1 | 0 1 0 0 | 1 0 15 1 | 0 2 1 0 |
| c | Full | 17 1 1 2 | 0 1 0 0 | 1 0 15 3 | 0 2 1 0 |
| d | In turn | 6 1 0 13 | 0 1 0 0 | 0 0 6 11 | 0 0 0 0 |
| d | Full | 6 1 0 14 | 0 1 0 0 | 0 0 6 13 | 0 0 0 0 |
| e | In turn | 8 1 0 11 | 0 1 0 0 | 0 0 7 10 | 3 0 3 0 |
| e | Full | 8 1 0 12 | 0 1 0 0 | 0 0 7 12 | 3 0 3 0 |

## Estimated standalone cost

Use actual provider token receipts and [Anthropic standard API prices](https://platform.claude.com/docs/en/about-claude/pricing) in USD per million tokens. Opus 5.5 input/output costs 4/20 and Sonnet 5.5 costs 2/10. No provider cache tokens were recorded. Price each pipeline on its own including locally reused calls. Exclude reference adjudication. These extrapolations assume the DEV turn length and proposal mix. They are neither invoices nor authorization to run.

| Variant | Extract calls | Verify | Recheck | USD per 100 | USD per 2,400 |
|---|---:|---:|---:|---:|---:|
| d | 50 | 18 | 5 | 1.44 | 34.58 |
| e | 100 | 27 | 5 | 2.13 | 51.02 |

Run `python -m decode_predict.combo_score` offline to reproduce [the metrics and stage usage](../reports/combo-dev.json). This requires the original private turn files, the shared transform usage receipts and runs/turn-dev/combo/{adjudication,extract,decisions}.json. The decisions log retains all proposals, checks and objections. The paid runner `python -m decode_predict.transform.combo` accepts `adjudicate` then `run`, checks the shared cache path, and limits concurrency to four. A changed adjudication or candidate digest requires new review. No TEST entry point is provided.
