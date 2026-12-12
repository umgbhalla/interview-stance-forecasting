# Archived two-axis model

Candidate selection now uses [C8 drift](drift.md). This model remains available for historical diagnostics only.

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
model.fit(t3_train, stances=t1_train)  # same source IDs, training fold only
answers = model.predict(questions[["topic"]])
model.plot("runs/dynamic/trajectory.png")
```

Each T3 row observes one labelled axis (1 policy, 2 industry). Placements
on the same day share a state. The axes start independently at Normal(0, 1).
The standard deviation of each Gaussian step is 0.5 times the square root
of elapsed years. Observation noise has standard deviation 0.75. These are
fixed pilot assumptions. NumPyro uses one CPU chain by default, seed 0,
400 warmup steps and 600 posterior draws. Check `model.divergences` after fitting.

Under zero drift the future mean equals the final training mean. The
synthetic example omits stances and rounds that mean on its known axis.
Real extraction uses zero for absent evidence. With T1 supplied the twin
excludes those placements from the walk. For each topic, it weights each
previous T1 vote by the posterior predictive density of that row's mapped
placement, averaged over draws at the last observed date. Nonzero placements
have mean weight one within topic. Missing placements get weight one.
The most heavily weighted stance wins, with ties going to the smaller label.
Unmapped known topics use their training mode. Unseen topics abstain.
This uses topic-specific examples of how axis positions relate to sentiment.

## Why the original walk missed all 27

On the original training folds, the map covered 12/16, 6/8 and 2/3 targets.
Five were unseen and two had tied axis weights. All six final axis means
were between -0.35 and +0.21. The walk predicted zero 20 times and abstained
seven times. None of the 115 training stances was neutral.

Policy goes from progressive to conservative and industry from insider to
outsider. Neither direction means approval. Of 115 original placements per
axis, 91 policy and 83 industry values were zero. Policy and stance had
matching signs 11 times and opposite signs 13 times. Industry was 13 and
19 respectively. The revised model scored 16/27 with five abstentions.

## Extended training split

On split #4530, 303/351 policy and 293/351 industry values were zero.
Policy sign matched stance 18 times and opposed it 29 times. Industry was
19 and 36. Four nonzero placements had neutral sentiment. No global sign
flip resolves this. The old map covered 107/138 all-source targets and
105/156 publisher targets. All revised fits had zero NUTS divergences.

| Method | All macro-F1 | Publisher macro-F1 |
| --- | ---: | ---: |
| Raw rounded axis | .0258 | .0214 |
| Majority | .1514 | .1484 |
| Topic mode | .2012 | .2161 |
| Dynamic weighted vote | .1906 | .2094 |

The walk changed only five topic-mode predictions on each track. It added
no measured gain over topic mode. The revised model got 74/138 and 88/156
correct and abstained 0 and 11 times. These are within-training development
results. Real held-out scoring requires approval of the 50-record audit.
