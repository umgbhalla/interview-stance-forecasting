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

## M5 hybrid

Use the quote twin from the LLM lane. Supply chronological train T1 and
train T3, plus the complete list of training episode dates from the
frozen manifest. Reuse the cache in `runs/llm_cache` between folds.
Uncached predictions call Sonnet and require a runtime API key.

```python
from decode_predict.cv import folds
from decode_predict.llm_twin import LLMTwin
from decode_predict.tabular import HybridTwin, MODELS, tabpfn_checkpoint

checkpoint = tabpfn_checkpoint()
for train, valid in folds(t1, dates):
    models = [TabularTwin(name, checkpoint=checkpoint) for name in MODELS]
    models.append(HybridTwin(LLMTwin(k=5), t3))
    for twin in models:
        twin.fit(train)
        predictions = twin.predict(valid[["topic", "date"]])
```

The default hybrid uses the depth-3 tree. Pass `model=` for another
learned backend. For each training date, the quote twin sees only earlier
training dates, with just date, topic and quote. For each validation fold
it sees only the fit block. It receives topic and date as the query.
Unknown topics and abstentions give zero quote stance. A topic with no
evidence never triggers a no-quote prompt.

Join T3 to the fit block by episode, source and date. Require one placement
on each axis per source. The two extra positions are means across all
sources on the latest preceding training date. They describe the speaker
and apply to unseen topics too. The first date has zero prior positions.
T2 retains its usual source order within each date.
