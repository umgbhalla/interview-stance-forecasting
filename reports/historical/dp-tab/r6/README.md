# Ben Affleck R6 TRAIN diagnostics, retired

**Do not use these results to choose a model.** The [recall audit](../../../../report/gold100-recall.md)
found that the extractor recovered six of 58 reference stances in the
review sample. Only two of 30 negative stances were recovered.
The curves below describe errors on extracted cases. They cannot measure
performance on all answers.

The [replay protocol](../../../../docs/next-stage.md) describes the input
pins, TRAIN scope and episode and tour resampling. The original run used
17 paired model or policy rows per validation question. The B2 camp line
was evaluated separately. No held-out questions were scored.

| Track | Validation questions | Episodes | Tours | Rule paths |
|---|---:|---:|---:|---:|
| Publisher | 39 | 6 | 5 | 156 |
| Inclusive | 44 | 11 | 9 | 176 |

The horizontal axis is the fraction of questions answered, ranked by
maximum sign probability. The vertical axis is the sign error rate among
those answers. A question shares one unit of weight across its labels.
The dotted line marks the 80% coverage target.

## Publisher

![Publisher TRAIN risk by coverage](publisher.png)

## Inclusive

![Inclusive TRAIN risk by coverage](inclusive.png)

## File verification

The [SHA-256 manifest](sha256.txt) covers the original warning, 14 derived
CSV files and both charts. Paths are relative to the directory containing
`runs/2026-12-12-dp-tab-r6/`. Run `shasum -a 256 -c reports/historical/dp-tab/r6/sha256.txt`
from the original checkout or use the absolute path to the manifest from
a private dataset checkout. The original PNGs are preserved byte for byte.
