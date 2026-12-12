# Opus and three-verifier TRAIN handoff

The revised V1 decision supersedes the earlier scale template. The original extractor did not pass the precision gate. The orchestrator authorized a new process with independent verification of every proposal and a parallel fresh validation. This is a change of acceptance rule.

The private runs/label-scale/manifest.json SHA256 is `a142a36eedfd9ba64d6c6d10a398965a6e6bd25845020d71a58148e36105858a`. Fourteen blind.json inputs contain 664 unique question-answer turns with 631 question IDs. The first 13 batches contain 50 each and the last contains 14. The 55 linked source IDs map to 54 appearances. Group by appearance across evaluation folds. Keep the 19 caption excerpts unverified. No unpaired answers were included.

| Input | Linked turns | Fresh draw |
|---|---:|---:|
| Legacy | 450 | 0 |
| Broadcast | 96 | 25 |
| Print | 70 | 14 |
| Government | 48 | 11 |

Fresh validation uses 50 distinct question IDs from the 214 new turns. Rank by SHA256 of `dp-fresh-20261212-v1|source_id` and keep the first turn for each question until 50. The input at fresh-50/blind.json has SHA256 `003c0b2891c0bab3278f7ab85eba0a4f15eadb5b4257135c46d84e69a2bc9eaa`. The same turns are included in the ordinary batches for V1. This design avoids the legacy audits and Gold100. Its results describe new publisher material. Individual coder blindness must be verified separately.

Each primary batch gets an independent Opus extraction. Three blind Sonnet votes decide whether to retain each proposal. A unanimous keep is strong, and two keeps are weak. A retained sign requires a majority. Exclude unresolved signs from modelling. Keep all votes and extractor identities outside predictor inputs. Two independent fresh coders and a panel review the validation union. Fresh sign agreement below 90% halts scaling.

To reproduce, stage the six private inputs under runs/label-scale/inputs with the names and hashes in `src/decode_predict/v1_manifest.py`. Run `python -m decode_predict.v1_manifest`. Changed inputs and attempts to overwrite a frozen assignment fail. The script makes no model calls and publishes no transcripts.
