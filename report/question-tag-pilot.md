# C5 · TRAIN question-tag pilot

**Stop.** The legacy five-tag model passed its tuning sample and failed
the next 30 questions. Keep the original registered features frozen.
Use the independent v3 reference for new TRAIN features.

Haiku 5.5 received only masked host questions from the screened population.
The reviewer checked each tag against the question text. Each column counts
correct categorical decisions out of 30. Every tag must reach 27/30.
The overall rate divides correct decisions by 150. These are exact-match
rates across all categories, including unknown and false.

| Round | Target type | Relationship | Framing | Format | Controversy | Overall |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 17 | 19 | 26 | 21 | 29 | 74.7% |
| 2 | 23 | 23 | 30 | 25 | 30 | 87.3% |
| 3 | 22 | 23 | 29 | 26 | 30 | 86.7% |
| 4 | 27 | 27 | 29 | 26 | 30 | 92.7% |
| 5 | 26 | 26 | 29 | 25 | 30 | 90.7% |
| 6 | 30 | 30 | 30 | 29 | 30 | 99.3% |
| Fresh check | 18 | 19 | 27 | 23 | 29 | 77.3% |

Rounds 1–6 used the same attribution-stratified sample and fixed source
grades. Changes clarified unresolved objects, personal actions and
format cues. Round 6 included synthetic examples based on pilot errors.
Its performance measures tuning. The new sample was drawn by seeded hash
from 75 remaining IDs with inclusion probability 30/75. Neither IDs nor
question strings overlapped the pilot. Both sets matched the frozen
host turns, with caption attribution checked from text only.

All 105 IDs received tags. The fresh check caught overuse of unknown,
including on explicitly named personal actions and institutional roles.
The automatic gate stopped before feature publication. No answers, gold
stance labels or held-out episodes entered tagging. The pilot grades are
local under runs/pilot and model responses remain under data/raw and the
shared cache. These checks do not validate the separate v3 ontology.

The owner retired this pilot in favor of reference codes. The later rounds
had already run when the stop reached the lane. The provisional
legacy-tags-r4.parquet snapshot retains only framing and controversy on
30 pilot IDs. Relationship is dropped. Episode metadata supplies format.
See [typed B3 results](typed-questions.md) for the replacement.
