# Tabular twins

Run `uv run --extra tabular pytest -q tests/test_tabular.py` for the baselines,
tree, forest, feature and hybrid tests. Run `scripts/test-tabular.sh` for all
nine CPU backends on synthetic data. The full run uses uv, Python 3.13, a C++
compiler, CMake and shasum. It installs a separate environment under
`runs/tabular-env` and downloads a checksum-verified TabPFN v2 checkpoint
to `runs/`. It updates the pandas API calls and sklearn mixin order in
fasttrees 1.3.1 and regenerates CORELS 1.1.29 bindings with Cython.
No model files go into git. Tests need no keys or real records.

```python
import pandas as pd
from decode_predict.tabular import TabularTwin, build_t2

records = pd.read_csv("tests/fixtures/tabular.csv")
table = build_t2(records)
twin = TabularTwin("tree")
twin.fit(table)  # or twin.fit(records)
print(twin.predict(pd.DataFrame({"topic": ["t0", "unseen"]})))
```

Use chronological train T1 rows with date, topic, integer stance (-2 to +2)
and boolean hedge. If present, split must be train. Preserve source order
on ties. The caller must enforce the frozen split and hand-check gate.
`table.examples` pairs each stance with the preceding history of its topic.
`table.snapshots` holds one row per topic at the final training date.
Both frames can be saved as Parquet. Slope is the least-squares change per
day (zero with no date variation). Recency counts days since the latest
answer. The other fields are last, mean, count and hedge_share. A cold
start has six zeros. Questions supply only topic. Repeated topics reuse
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

For M5, attach numeric `quote_stance`, `axis_1`, `axis_2` columns to **both**
frames and use `TabularTwin("tree", hybrid=True)` or another learned model.
The producer must use only earlier training quotes and T3 positions for
each example, then all training history for snapshots. Zero-fill missing
history upstream. The hook makes no LLM calls and cannot verify the
provenance of externally supplied features. Unseen topics get zeros.
