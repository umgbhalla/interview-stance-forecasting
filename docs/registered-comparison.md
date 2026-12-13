# Registered comparison · TRAIN preflight

The [original registration](../reports/prereg/README.md) governs this
comparison. The default command reconstructs the TRAIN receipt only.
It reads no terminal inputs. From the repository root use the TRAIN
label-scale directory, the folder with both TRAIN occasion parquets and
the published TRAIN host-topic final.json.

```sh
mkdir -p runs
snapshot=$(mktemp -d runs/check.XXXXXX)
git archive af3cbae8eb06ff5de3c467220371ec37557868f3 src/decode_predict | tar -x -C "$snapshot"
cp src/decode_predict/terminal_eval.py "$snapshot/src/decode_predict/"
HF_HUB_OFFLINE=1 PYTHONPATH="$snapshot/src" .venv/bin/python scripts/registered-comparison.py \
  --scale "$TRAIN_SCALE" --folder "$TRAIN_OCCASION_DIR" --topics "$TRAIN_FINAL_JSON"
```

The exact historical preflight requires the privately retained, original codebook in an isolated checkout. See [redaction notes](redaction.md). Never commit that input. The archived model package is required for the registered source hashes.
The check compares the complete TRAIN receipt including the posterior
state. The evaluator is separate from the original model package.

The owner hand-check remains a separate gate. The one-look command is
disabled pending a verified owner release. The pairing ledger pins
appearance IDs and windows. The runner checks the matching occasion
crosswalk before issuing forecasts from pre-answer fields. It verifies
the outcome digest only after forecasting. It checks all linked IDs and
eligible totals before reserving the single evaluation directory.
A failed alignment cannot silently reduce the comparison cohort.

Use only the designated scoring cowtree. The local directory reservation
prevents repeat runs there. It cannot enforce exclusivity across machines.
Coordinate the single run through the project board. Preserve the result
and input receipt without rerunning for presentation changes.
