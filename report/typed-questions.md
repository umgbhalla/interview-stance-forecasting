# B3 typed questions · TRAIN only

Fixed five-neighbor diagnostics on provisional v1 quote signs. All queries use earlier training folds. X and unresolved N targets are excluded.
The placebo appends random-looking identifiers to person roles, preserving type. The reference codes are fixed. This tests embedding sensitivity and cannot test how the independent coder would relabel a changed question.
Brier loss for P(negative) with paired 95% episode bootstrap intervals. Negative tags minus placebo favors reference tags.

| Track | Sample | Questions | Typed BGE | Placebo BGE | Placebo minus typed | Reference tags minus placebo |
|---|---|---:|---|---|---|---|
| publisher | changed | 9 | 0.2208 [0.0411, 0.2899] | 0.1838 [0.0213, 0.2658] | -0.0370 [-0.0999, -0.0009] | -0.0005 [-0.0557, 0.0821] |
| publisher | all | 45 | 0.1443 [0.1012, 0.2113] | 0.1451 [0.1009, 0.2068] | 0.0008 [-0.0197, 0.0141] | 0.0260 [0.0019, 0.0695] |
| inclusive | changed | 11 | 0.1889 [0.0423, 0.2615] | 0.1586 [0.0304, 0.2408] | -0.0303 [-0.0799, -0.0007] | -0.0076 [-0.0512, 0.0590] |
| inclusive | all | 53 | 0.1438 [0.1009, 0.2083] | 0.1462 [0.1007, 0.2119] | 0.0024 [-0.0147, 0.0165] | 0.0332 [0.0081, 0.0834] |

## Scope and reproduction

The reference codes have a small point advantage on changed rows, with
intervals spanning zero. The placebo can change which neighbors a question
retrieves. The changed subset is too small to clear identity leakage.
The four reference fields stay fixed under the intervention. No machine
tags were regenerated. This comparison is exploratory and does not select
a model or validate the frozen v3 labels.

Run from the lane root with the versioned TRAIN files and cached BGE assets.

```sh
HF_HUB_OFFLINE=1 python -m decode_predict.typed_questions \
  ~/projects/decode-predict/decode-predict/data/derived/ben-affleck/host_questions_reference.csv
```

The feature file data/derived/ben-affleck/host_features_v3.parquet
contains 105 aligned IDs, unit vectors of length 384, masked word counts,
four closed codes and a deterministic title-based format heuristic.
The eligible_v3 flag excludes one X and one N02 item from diagnostics.
The file SHA256 is 6e5c44e880e76ee9ebf101c85a9e930d2af23614dbe4fcb367902d1b576852ef.

The separate retrieval pass embeds ref_target and compares it with both
framings of each of ten survey anchors. It writes five distinct candidates
for each of 103 eligible questions to runs/typed-questions/candidates.csv.
These 515 proposals have no verified dimension, scale or polarity match.
None is accepted for B0. The script makes no provider calls.
