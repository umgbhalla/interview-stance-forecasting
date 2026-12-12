# Ask the frozen Ben Affleck model

Run from the repository root in the synced environment. This example works offline.

```sh
python -m decode_predict.ask --question "How did you choose the cast for your new film?" --occasion press_tour --topic E02.5
```

The model estimates the probability of a negative stance **given an eligible stance on the question's target**. The example gives 0.210388 versus uniform 0.333333. It cannot predict whether Ben Affleck will answer or what words he will use. Questions with the same topic and occasion receive the same forecast. An optional ISO date must follow 2024-11-13, the last TRAIN date. P3 has no time effect.

Omit `--topic` to use one Opus topic coder with Anthropic credentials and the shared transform cache. The CLI sends the masked question without answer, date, occasion or previous turns. Use self-contained questions. The decision instructions in `configs/ask-topic.txt` come from lines 10–13 of the frozen host-topic coder brief (SHA256 9d3cc9fabe8be765d7fea6f94f5bea9192d8b3cbf0e756deef002648efa558d9). The API receives the codebook inline and returns a single structured record. P3 uses only the chosen code and supplied occasion. Run with `--help` for occasion codes and see [the topic bank](../research/topic_bank.csv) for manual codes.

Cell effects add on the logit scale. P3 integrates over posterior uncertainty to produce the probability. Counts are distinct TRAIN questions and overlap across terms. A root code has no separate leaf effect. The CLI warns below three exact topic observations. X and N codes use the registered pooled missing category.

The [numeric state](../reports/terminal/p3-state.json) contains 84 cells. To recover it from pinned TRAIN inputs, run `scripts/export-p3.py --scale LABEL_SCALE_DIR --folder OCCASION_DIR --topics FINAL_JSON` with the archived b8c9900 source on PYTHONPATH, from the repository root. It checks the TRAIN row digest and all five [registration](../reports/prereg/train-fit.json) digests. Asking a question requires no fit or outcome file.
