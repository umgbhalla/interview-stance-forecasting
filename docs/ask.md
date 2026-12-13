# Ask the frozen Ben Affleck model

Run from the repository root in the synced environment. This example works offline.

```sh
python -m decode_predict.ask --question "How did you choose the cast for your new film?" --occasion press_tour --topic E02.5
```

The model estimates the probability of a negative stance **given an eligible stance on the question's target**. The default is **calibrated P3**. The example gives 0.188136 versus uniform 0.333333. Add `--raw` for the registered P3 probability of 0.210388. It cannot predict whether Ben Affleck will answer or what words he will use. By default P3 gives questions with the same topic and occasion the same forecast. An optional ISO date must follow 2024-11-13, the last TRAIN date. P3 has no time effect.

Omit `--topic` to use one Opus topic coder with Anthropic credentials and the shared transform cache. The CLI sends the masked question without answer, date, occasion or previous turns. Use self-contained questions. The decision instructions in `configs/ask-topic.txt` come from lines 10–13 of the frozen host-topic coder brief (SHA256 9d3cc9fabe8be765d7fea6f94f5bea9192d8b3cbf0e756deef002648efa558d9). The API receives the codebook inline and returns a single structured record. P3 uses only the chosen code and supplied occasion. Run with `--help` for occasion codes and see [the topic bank](../research/topic_bank.csv) for manual codes.

The [frozen Platt link](../reports/prereg/W_C-platt.json) was fitted to earlier-prefix predictions for 149 TRAIN questions. Whether it improves forecasts on new interviews remains open. The [W_C addendum](../reports/prereg/W_C-addendum.md) treats calibration as a secondary test. The primary comparison and benchmark use raw P3.

Cell effects add on the logit scale. P3 integrates over posterior uncertainty to produce the probability. Counts are distinct TRAIN questions and overlap across terms. A root code has no separate leaf effect. The CLI warns below three exact topic observations. X and N codes use the registered pooled missing category.

The [numeric state](../reports/terminal/p3-state.json) contains 84 cells. To recover it from pinned TRAIN inputs, run `scripts/export-p3.py --scale LABEL_SCALE_DIR --folder OCCASION_DIR --topics FINAL_JSON` with the [archived model source](https://github.com/umgbhalla/interview-stance-forecasting/tree/af3cbae8eb06ff5de3c467220371ec37557868f3) on PYTHONPATH, from the repository root. It checks the TRAIN row digest and all five [registration](../reports/prereg/train-fit.json) digests. Asking a question requires no fit or outcome file.

## Compare wording with P11

**P11 exploratory, TRAIN only, not confirmed.** The calibration applies only to P3. Use `--raw --model p11` to compare registered P3 and unchanged P11. Use this offline example to compare both probabilities for the same host question.

```sh
python -m decode_predict.ask --question "Was Matt a nightmare?" \
  --occasion press_tour --topic E02.1 --model p11 \
  --invites negative --tone neutral --qtype opinion
```

Omit any or all framing flags to have one Opus coder fill the missing categories from the masked question alone. Supplied fields take precedence. Omitting the topic also uses the separate topic coder. Both transformations use the shared cache. The numeric models compute the probabilities locally.

For these two invented questions, the topic was fixed to acting performance (E02.1) and the occasion to press tour. Opus tagged both as neutral tone and opinion.

| Question | Invitation | Calibrated P3 | Raw P3 | P11 |
|---|---|---:|---:|---:|
| Was Matt great? | Positive | 20.63% | 23.19% | 21.27% |
| Was Matt a nightmare? | Negative | 20.63% | 23.19% | 36.37% |

These estimates describe model behaviour. Only three TRAIN questions had this exact topic. See the [framing analysis](../reports/train/framing/README.md) for the limited overlap across invitation types. The [W_C registration](../reports/prereg/W_C.md) remains P3 versus uniform.

The [P11 state](../reports/train/framing/ask-p11.json) contains 206 cells. To reproduce it, run `python scripts/export-ask-p11.py --scale LABEL_SCALE_DIR --folder OCCASION_DIR --topics HOST_TOPIC_DIR/final.json --frames HOST_FRAMING_DIR`. The export checks the pinned TRAIN inputs and both invitation contrasts before writing.
