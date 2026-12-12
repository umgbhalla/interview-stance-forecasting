# Dynamic stance twin

Run the synthetic example from the repository root.

```sh
uv run --extra dynamic python -m decode_predict.dynamic
uv run --extra dynamic --with pytest pytest -q tests/test_dynamic.py
```

The example uses only the CSVs in `data/fixtures/dynamic/`. It prints the
integer forecasts and NUTS divergence count and writes
`runs/dynamic/trajectory.png`. The bands show pointwise posterior 5th and
95th percentiles of the latent training trajectory. They can extend outside
the observation scale. The test checks means and variances against direct
Gaussian conditioning on the synthetic dates.

## Integration

Pass pandas DataFrames. Build the unique topic-to-axis table from training
data only. The synthetic table assigns one topic to each axis by design.
The caller must restrict T3 to the frozen training episodes. If either input
has a split column, all rows must be marked train.

```python
from decode_predict.dynamic import DynamicTwin

model = DynamicTwin(topic_axes)  # topic, axis
model.fit(t3_train)  # long T3 with ISO date, axis and position
answers = model.predict(questions[["topic"]])
model.plot("runs/dynamic/trajectory.png")
```

Each T3 row observes one labelled axis (1 policy, 2 industry). Placements
on the same day share a state. The axes start independently at Normal(0, 1).
The standard deviation of each Gaussian step is 0.5 times the square root
of elapsed years. Observation noise has standard deviation 0.75. These are
fixed pilot assumptions. NumPyro uses one CPU chain by default, seed 0,
400 warmup steps and 600 posterior draws. Check `model.divergences` after fitting.

Under zero drift the future mean equals the final training mean at every
horizon. Uncertainty increases with time. Predictions round the mapped
axis mean to the nearest integer, clip to [-2, 2] and preserve input order.
Unmapped topics and axes with no observations yield None. This assumes the
topic and axis share polarity. Topics on one axis get the same prediction.
Validate the mapping before using real records. Real held-out scoring
requires approval of the 50-record hand check.
