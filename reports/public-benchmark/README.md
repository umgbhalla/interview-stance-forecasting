# Interview stance benchmark release

[Download version 2.1](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/tree/af02063c1e2701f258c29a8bf159bb279a85bee3) and run `shasum -a 256 -c SHA256SUMS` from its root. The [manifest](SHA256SUMS) has SHA256 `0202726cfe2996f5abb0b2ee4c1270a83d2b5af3a9a9cd281ac1cca788a95acc`. It covers all 23 companion files. The 16 data and model files from [v2](../public-v2/README.md) retain their original bytes.

Use the [dataset card](../../docs/model-card.md) for a runnable example and the full study report. The [datasheet](../../docs/datasheet.md) covers attribution, sampling, intended use and limitations. [Croissant 1.0](croissant.json) describes 13 CSV tables with field mappings and file hashes. Its URLs follow the current dataset. Use the pinned snapshot above for exact reproduction.

| Configuration | Split | Input | Score against |
|---|---|---|---|
| `train_folds` | train | `benchmark/train.csv` includes fold assignments | 149 distinct questions in folds 1 through 4 |
| `sealed_2026` | test | `labels-sealed.csv` covers W_A and W_B | 90 distinct questions from 2025 and 2026 |

The TRAIN table is a many-to-one join of `labels-train.csv` and `benchmark/train-folds.csv` on question ID. It preserves label order. The scorer checks the original label and fold files by hash. Supply exactly one `question_id,p_neg` row per required question. P0 and P3 aggregates are in `benchmark/reference.json`. Both later windows have published outcomes, so scores on them are retrospective.
