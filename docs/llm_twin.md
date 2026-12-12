# Historical references only

These Sonnet and hybrid-tree results were recorded before the 2026-12-12 owner decision.
They are excluded from candidate rankings, feature construction and evaluation.
The predictor and no-transcript prompt have been retired. Preserve old cache
receipts for provenance only. Do not refresh or replay them for a new run.

## Frozen training split 4530

The run used private dataset revision
`ab91ee16253523c977614d2509a56e9e771ab30f` and three expanding validation
windows per track. No held-out answers were used. The tracks cover different
dates and validation records.

| Reference | Track | Macro-F1 | Correct | Abstained |
| --- | --- | ---: | ---: | ---: |
| LLM ceiling (k=5) | All sources | 0.1927 | 74/138 | 0 |
| Leak probe (k=0) | All sources | 0.2288 | 74/138 | 25 |
| LLM ceiling (k=5) | Publisher | 0.2179 | 93/156 | 0 |
| Leak probe (k=0) | Publisher | 0.2210 | 81/156 | 28 |
| hybrid-tree (retired) | All sources | 0.1891 | 76/138 | 0 |
| hybrid-tree (retired) | Publisher | 0.2211 | 91/156 | 0 |

The **LLM ceiling** used up to five masked earlier quotes on the topic.
“Ceiling” is a reference label. Its score does not bound candidate performance.
For 11 publisher targets there were no eligible quotes and it reused the prior.
The **leak probe** used the same prompt with no quotes. All remaining
abstentions were explicit model choices. Agreement alone cannot establish
whether the model recognized a person. The earlier forced-choice Haiku and
Sonnet guesses in probe.parquet were a separate experiment.

The archived **hybrid-tree** at `a1f4c1b` used Sonnet forecasts as inputs.
It made the same decisions as the standalone tree on both tracks.
These historical figures are separate from the host-question sign study.

## Current boundary

LLMs may transform source evidence into masked text, cited stances, topics,
rubric labels, embeddings and training features. A model guess of a future
answer is never an extracted feature. Candidate forecasts come from tabular
models, content retrieval, dynamic inference or hybrids of these methods.
Deterministic code compares their outputs with recorded labels.
