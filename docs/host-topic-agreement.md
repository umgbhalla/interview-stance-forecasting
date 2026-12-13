# TRAIN host-topic agreement

See the [standalone codebooks](codebooks/README.md) for the topic hierarchy, framing definitions, agreement counts and Stance Point crosswalk.

Opus and Sonnet independently coded the same 347 host questions using only host text. They agreed on 79.8% of parents and 66.9% of exact codes. Batch 005 had the lowest agreement at both levels.

| Batch | Questions | Same parent | Parent kappa | Same leaf | Leaf kappa |
|---|---:|---:|---:|---:|---:|
| 001 | 50 | 44 | .8567 | 36 | .6972 |
| 002 | 50 | 43 | .8343 | 35 | .6862 |
| 003 | 50 | 44 | .8411 | 34 | .6543 |
| 004 | 50 | 43 | .8438 | 43 | .8480 |
| 005 | 50 | 29 | .5443 | 24 | .4586 |
| 006 | 50 | 38 | .6933 | 28 | .5226 |
| 007 | 47 | 36 | .7022 | 32 | .6441 |
| Pooled before resolution | 347 | 277 | .7749 | 232 | .6564 |
| Final vs original references | 94 | 82 | .8557 | 72 | .7556 |

Each question ID contributes once, regardless of confidence or number of answers. Pooled Cohen's kappa uses the full paired distribution. Leaf means exact bank code, including root-only assignments. A blank parent defaults to the code itself only for a bank root. All N and X assignments count here.

The Opus resolver reviewed all 115 exact-code disagreements. It chose the Opus code 91 times, the Sonnet code 23 times and another code once. The last row compares final codes with the original references on overlapping IDs only. It measures concordance and cannot establish accuracy.

Run `python -m decode_predict.host_topic_agreement --reference PATH_TO_HOST_QUESTIONS_REFERENCE_CSV` from the repository root with the private packets and coder files under `runs/host-topic/`. Compare stdout with the [aggregate report and input hashes](../reports/host-topic-agreement.json). The check rejects missing or duplicate IDs, invalid bank mappings and final codes inconsistent with the two coders or the resolution file.
