# Tabular twins

Run `scripts/test-tabular.sh` or
`uv run --locked --extra tabular pytest -q tests/test_tabular.py`.
Both run every backend on synthetic data. Use Python 3.13 with a C++
compiler and CMake. On first use the tests download a checksum-verified
TabPFN v2 checkpoint to `runs/`. Set `DP_TABPFN_CHECKPOINT` to supply a
trusted local file instead. Tests need no keys or real records.

The tabular extra uses two local wheel builders under `compat/`. They
fetch SHA-256 pinned upstream source archives from PyPI on first build.
fasttrees 1.3.1 needs modern pandas calls, sklearn mixin order and updated
dependency bounds. CORELS 1.1.29 needs regenerated Cython bindings and
a fix for default-only rule lists. The original predictor reads an
uninitialized flag when the list contains no antecedents, so it can
ignore a true default. Both builds run in temporary directories.

```python
import pandas as pd
from decode_predict.tabular import TabularTwin, build_t2

records = pd.read_csv("tests/fixtures/tabular.csv")
table = build_t2(records)
twin = TabularTwin("tree")
twin.fit(table)  # or twin.fit(records)
print(twin.predict(pd.DataFrame({"topic": ["t0", "unseen"], "date": "2021-02-01"})))
```

Use chronological train T1 rows with date, topic, integer stance (-2 to +2)
and boolean hedge. If present, split must be train. Preserve source order
on ties. The caller must enforce the frozen split and hand-check gate.
`table.examples` pairs each stance with strictly earlier UTC dates for its topic.
Dates never split an episode. A multi-date episode is rejected.
`table.snapshots` holds one row per topic at the final training date.
Both frames can be saved as Parquet. Slope is the least-squares change per
day (zero with no date variation). Recency counts days since the latest
answer. The other fields are last, mean, count and hedge_share. A cold
start has six zeros. Questions supply topic and date. Recency advances to that date. Repeated topics reuse
the same training history and outputs follow input order.

- `last-stance` abstains with None on an unseen topic. `majority` uses the
  global training mode, breaking ties toward the lower stance.
- `tree` has maximum depth 3. `random-forest` uses sklearn defaults with
  seed 0. `tabpfn` takes a local v2 classifier path via `checkpoint=`.
- `gosdt` and `corels` use binary indicators above training quartiles.
  GOSDT has depth budget 3 and a 30-second solver limit. CORELS uses
  single-feature antecedents.
- `fft`, `corels` and `rulefit` fit one binary model per boundary between
  observed stances. The count of positive decisions selects the stance
  rank, even when votes disagree. Single-class training always yields
  that class for learned models.

## Historical diagnostics

Hybrid-tree and the LLM references are excluded from selection. Historical
five-class comparisons use T1 and answer-derived topics. They cannot select
a model for the host task. The tabular diagnostics script balances validation
windows without splitting episodes and uses paired episode resampling.
Retain the T2 as_of timestamp when serializing the two frames.

The primary harness takes only screened, masked host inputs and earlier
training labels. See [the evaluation protocol](host-eval.md).
