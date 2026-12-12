# Ben Affleck · DEV label quality

These are 50 TRAIN development passages. The independent production double-code and its 15% overlap are pending. No production alpha or review-queue size is available.

## Sign recovery by reference version

Each fraction counts correct signs over all reference stances, including misses. In-turn requires evidence in the supplied answer. Full DEV retains expanded-context evidence. Extra outputs have no matched claim. Contested decisions are recorded separately from the production queue.

| Reference | Engine or path | In-turn | Full DEV | Extras | Contested |
|---|---|---:|---:|---:|---:|
| Original proxy | opus | 21/27 (77.8%) | 21/30 (70.0%) | 15 | — |
| Original proxy | sonnet | 8/27 (29.6%) | 8/30 (26.7%) | 7 | — |
| Original proxy | haiku | 10/27 (37.0%) | 10/30 (33.3%) | 6 | — |
| Adjudicated | c | 33/38 (86.8%) | 33/41 (80.5%) | 3 | — |
| Adjudicated | d | 13/38 (34.2%) | 13/41 (31.7%) | 0 | 1 |
| Adjudicated | e | 16/38 (42.1%) | 16/41 (39.0%) | 6 | 1 |

Adjudication changed the reference and used the Opus agent disagreements. The two sets of fractions cannot be used as a head-to-head ranking. See [original matching](turn-dev.md) and [adjudication and paths c–e](combo-dev.md).

## Diagnostic Krippendorff alpha

Pairs share a reviewed original DEV claim and overlapping evidence. Two claims in one passage can each count. Alpha uses nominal categories. Class columns test one sign versus the rest. A dash indicates no variation or no pairs.

| Pair | Claims | Leaf | Parent | Sign | Negative | Neutral | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| haiku / opus | 10 | 0.265 | 0.428 | 1.000 | 1.000 | — | 1.000 |
| haiku / sonnet | 9 | 0.422 | 0.614 | 1.000 | 1.000 | — | 1.000 |
| opus / sonnet | 9 | 0.757 | 0.742 | 1.000 | 1.000 | — | 1.000 |

Conditioning on both engines finding a claim can inflate agreement. The small overlap cannot certify extraction quality or meet the production double-coding requirement. The engines also received different context. No adjudicated output was used as an independent rating.

Reproduce offline with `python -m decode_predict.dev_agreement PATH_TO_TURN_DEV` from the repository root. Supply the private DEV directory with dev-host.csv and the three frozen coder files. The report uses only DEV and exports aggregates.
