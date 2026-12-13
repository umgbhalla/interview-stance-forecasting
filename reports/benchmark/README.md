# Interview stance benchmark

Download the public CSV files from [Ben Affleck Interview Stances](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances). Keep [train-folds.csv](train-folds.csv) next to [score.py](score.py). The scorer needs only Python 3 and checks the release label file and TRAIN membership hashes. Input is a CSV with exactly two columns, `question_id,p_neg`. Provide one finite probability in [0, 1] per required question. Duplicate, missing or additional IDs fail validation.

| Config | Required submission | Input label file | Uniform log loss | P3 log loss |
|---|---|---|---:|---:|
| train_folds | 149 distinct validation questions | labels-train.csv | .598445 | .577082 |
| sealed_2026 | 90 distinct eligible questions across W_A and W_B | labels-sealed.csv | .604424 | .581090 |

Run from the repository root with a downloaded CSV folder and a submission.

```sh
python reports/benchmark/score.py train_folds PUBLIC_CSV_DIR submission.csv
```

For a historical public submission, replace `train_folds` with `sealed_2026`. This latter config includes **both** 2025 and 2026 windows. Outcomes are already public. New submissions are retrospective and cannot establish prospective performance. The project’s original one-look comparison remains closed.

## TRAIN membership and forecasting

Join the membership map on question ID before training. The original host screen excluded 11 of 347 questions before updated host codes were added. Retain that screen even when newer codes would change it. Fold −1 is always excluded. Fold 0 contributes 187 warmup questions. For fold k, train on all rows where 0 ≤ fold < k, then forecast the whole validation block without updating within it.

| Fold | Start inclusive | End exclusive | Questions |
|---|---|---|---:|
| 1 | 2011-01-01 | 2013-01-01 | 39 |
| 2 | 2013-01-01 | 2016-01-01 | 60 |
| 3 | 2016-01-01 | 2019-01-01 | 31 |
| 4 | 2019-01-01 | 2025-04-17 | 19 |

Only use features available before the answer, such as host codes and occasion. Keep all rows for a question together. Use appearance_id to group aliases. Never use validation sign, answer topic, proposal votes, stance counts or IDs as predictors. P3 pools host parent, nested leaf and occasion, with parent and leaf interactions with occasion. X and N host codes use a common missing category. The Platt link is excluded from this benchmark.

To reproduce a P3 TRAIN submission with the repository environment, put the TRAIN labels and occasion files under `public-data` and run:

```sh
python - <<'PY'
from pathlib import Path
from decode_predict.train_calibration import forecast, train_rows
rows = forecast(train_rows(Path("public-data")))
p = rows.drop_duplicates("question_id")[["question_id", "p_neg"]]
p.to_csv("submission.csv", index=False)
PY
python reports/benchmark/score.py train_folds public-data submission.csv
```

For uniform, assign 1/3 to every row of the submission. The [reference scores](reference.json) include every fold and pooled result. The historical window scores come directly from [the registered result](../terminal/result.json).

## Scores

The primary metric is mean Bernoulli log loss in nats for negative versus neutral or positive, conditional on an eligible on-target stance. Floor the probability of the observed class at 1e-15 for the logarithm. Average losses within each question first, then across questions. Brier is the mean squared probability error against binary stances with the same weights. ECE uses ten equal-width bins of predicted probability, assigning 1 to the last bin. Sum the absolute probability residual total in each bin and divide by the total number of questions. Pooled scores use all questions directly. Lower is better for each score.
