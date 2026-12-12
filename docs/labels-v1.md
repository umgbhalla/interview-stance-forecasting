# Ben Affleck TRAIN labels V1

V1 matched **116 of 118 signs** on the fresh validation panel (98.3%). This clears the 90% sign agreement stop rule. It does not establish that the labeller finds all stances. The protocol changed after the original [Gold100 panel](panel-results.md). The orchestrator authorized scale with three blind verifiers and a fresh sign agreement check. The original precision results remain on record.

## Inventory

The [frozen manifest](v1-manifest.md) covers 664 TRAIN turns and 631 questions in 14 batches. The Opus agent proposed 917 stances in 442 turns. Each proposal received three Sonnet votes. Two or three keep votes retain a proposal. Strong means three keep votes and weak means two. A majority sign requires two matching signs, including neutral. One weak proposal had one positive, one neutral and one rejection. It remains unresolved. Keep/drop confidence does not measure sign certainty.

| Scope | Proposals | Negative | Neutral | Positive | Unsigned | Strong | Weak | Turns | Questions | Episodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Accepted | 827 | 278 | 16 | 532 | 1 | 795 | 32 | 394 | 378 | 50 |
| Resolved | 826 | 278 | 16 | 532 | 0 | 795 | 31 | 393 | 377 | 50 |
| Eligible before host checks | 670 | 224 | 15 | 431 | 0 | 648 | 22 | 361 | 347 | 44 |

Use `model_eligible` before joining to host features. It requires a resolved on-target stance outside X categories and N01. This removes 138 off-target labels and 18 further topic exclusions. One N02 remains subject to host screening. The 670 rows represent 43 appearances, including 13 labels from unverified caption excerpts. Retain appearance IDs when constructing time folds. Keep engine, confidence, verifier votes and answer features out of predictors.

The private labels-v1.parquet keeps every proposal, including 90 rejections. Its SHA256 is `399643bda8762812919a34250b2760d2646a0fc8a0dbe71921e9b2797e8a3147`. The unique stance_id appends `:s:` and the one-based proposal number to source_id. The original value is preserved. Fifteen batch 006 negative proposals used a positive intensity. Use sign for the verifier majority and verified_value for that sign applied to the absolute extractor intensity, with minimum magnitude one for a nonzero sign. turns-v1.parquet retains the 664 turn IDs, relations, provenance and engine tags including empty turns.

## Verifier agreement

[Per-batch Fleiss kappa and pooled alpha](../reports/labels-v1-merge.json) describe the three verifier outputs. Fleiss kappa for keep/drop is .7372. With rejection and each of the three signs as four distinct categories it is .9076. Keep/drop kappa ranges from .4291 to .9476 by batch. Batch 006 vote files 2 and 3 are byte-identical. This observation alone cannot establish whether their runs were independent.

For nominal Krippendorff alpha on sign, treat rejections as missing and count only the 827 proposals with at least two keep votes. Alpha is .9862 overall and .9963 / .8367 / .9893 for negative / neutral / positive against the rest. These figures measure agreement after the extractor proposed a stance. They do not measure independent discovery.

## Fresh 50

A separate V1 run on the 50 reserved publisher turns proposed 127 stances, retaining 118 strong and four weak. An independent Opus agent proposed 113 and a Sonnet agent proposed 79. Use the dedicated fresh outputs for evaluation, separate from the corresponding production batch entries.

Within each turn, start with V1 proposals, then add the independent Opus and Sonnet proposals. Greedily match in descending order of evidence token-set Jaccard similarity at least .30 to an existing group member, at most once per coder per group. Tokens are lowercase ASCII letters and apostrophes. New groups retain unmatched proposals. Choose a representative deterministically by hash without consulting signs. Mask coder identities and prior decisions. The panel of three Sonnet and two Opus agents accepted 138 of the 145 groups. This proxy can miss statements overlooked by all three coders. Similar evidence can express different targets, and paraphrases with disjoint spans can count twice.

| Panel sign | V1 negative | V1 neutral | V1 positive | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Negative | 38 | 0 | 0 | 7 | 38/41 | 38/45 |
| Neutral | 0 | 2 | 0 | 2 | 2/4 | 2/4 |
| Positive | 0 | 2 | 76 | 11 | 76/77 | 76/89 |
| Extra | 3 | 0 | 1 | 0 | | |

[Fresh results](../reports/labels-v1-fresh.json) include all three comparisons. V1 and the panel found stances together in 40 turns, each alone in one, and neither in eight. Cohen's kappa is .8645. On matched signs V1 versus panel alpha is .9641. All four neutral references matter to the reported neutral scores. This sample excludes legacy turns and unverified captions.

## Replay

Use the private dataset umgbhalla/decode-predict-stage1 under runs/2026-12-12-dp-labels/label-scale. Restore manifest.json and expand private-v1-inputs.zip into runs/label-scale. Run `python -m decode_predict.v1_merge` to regenerate the two Parquet files and merge-v1.json. Run `python -m decode_predict.v1_validation` for fresh metrics. Compare the per-file SHA256 values in release.json and merge-v1.json. No model calls are required.
