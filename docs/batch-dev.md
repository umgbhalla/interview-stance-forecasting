# Ten-turn Opus API diagnostic on TRAIN DEV

**Keep the independent agent as the provisional coder.** The API candidate d-prime fails the two-stance tolerance whether measured by total outputs or by correctly signed matches. It also fails both [precision and recall gates](full-brief-dev.md). No d-prime TEST scoring.

| Sign | Independent c outputs | API outputs | Independent c correct | API correct | API precision | In-turn recall | Full recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Negative | 18 | 10 | 17 | 8 | 80.0% | 8/20 | 8/21 |
| Neutral | 4 | 0 | 1 | 0 | Undefined | 0/1 | 0/1 |
| Positive | 17 | 11 | 15 | 8 | 72.7% | 8/17 | 8/19 |

Each cell contains predicted negatives, neutrals, positives and misses. Extra outputs count against precision. Use the same reviewed target, dimension and span rule as the [adjudicated DEV comparison](combo-dev.md).

| Scope | Gold negative | Gold neutral | Gold positive | Extra |
|---|---|---|---|---|
| In turn | 8 0 1 11 | 0 0 0 1 | 1 0 8 8 | 1 0 2 0 |
| Full | 8 0 1 12 | 0 0 0 1 | 1 0 8 10 | 1 0 2 0 |

## What ran

Five groups of ten in frozen passage order, full system brief, masked question and answer, no verifier. A rejected schema with ten repeated objects was replaced by an array with ten checked slot IDs. [Opus 5.5 requires adaptive thinking](https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5). A manual 8,000-token reasoning budget is unsupported. The first max-effort request exhausted 32,768 tokens on reasoning alone and produced no usable labels. The completed run used high effort with the same combined ceiling. The provider reported 1,979, 1,984, 1,289, 1,383 and 703 thinking tokens. This measures adaptive high effort only. It cannot establish how a fixed 8,000-token reasoning allocation would perform.

At [standard API rates](https://platform.claude.com/docs/en/about-claude/pricing), five successful calls cost an estimated $0.3864 for 50 turns. The failed max-effort request separately recorded 22,322 five-minute write tokens, 2,490 ordinary input tokens and 32,768 output tokens, an estimated $0.7769. These estimates use provider receipts and exclude any invoice adjustments.

Run `python -m decode_predict.batch_score` offline with private turn-dev inputs, batch-dev/extract.json and shared usage receipts to reproduce [the report](../reports/batch-dev.json). The [scale templates](label-scale.md) contain no production records.
