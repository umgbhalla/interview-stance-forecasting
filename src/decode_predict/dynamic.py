"""Two anchored ideal points per date, fitted only to training T3 placements."""

from datetime import date
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from jax import random
from numpyro.infer import MCMC, NUTS


def _walk(time, axis, placements, gaps):
    """Independent Brownian motion on each labelled axis, in years."""
    initial = numpyro.sample("initial", dist.Normal(0, 1).expand((2,)).to_event(1))
    path = initial[None]
    if len(gaps):
        steps = numpyro.sample(
            "steps", dist.Normal(0, 1).expand((len(gaps), 2)).to_event(2)
        )
        increments = steps * jnp.sqrt(gaps[:, None]) * 0.5
        path = jnp.concatenate([path, initial + jnp.cumsum(increments, axis=0)])
    numpyro.deterministic("position", path)
    numpyro.sample(
        "placement", dist.Normal(path[time, axis], 0.75).to_event(1), obs=placements
    )


def _check_training(frame):
    if "split" in frame and not frame["split"].isin(["train"]).all():
        raise ValueError("expected train rows only")
    if not frame["axis"].isin([1, 2]).all():
        raise ValueError("axis must be 1 or 2")


class DynamicTwin:
    """Fit on long T3. The training topic map uses the same polarity as T3."""

    name = "dynamic"

    def __init__(self, topic_axes: pd.DataFrame, *, seed=0, warmup=400, samples=600):
        _check_training(topic_axes)
        if topic_axes.topic.isna().any() or not topic_axes.topic.is_unique:
            raise ValueError("expected one axis per topic")
        self.topic_axes = topic_axes.set_index("topic")["axis"].to_dict()
        self.seed = seed
        self.warmup = warmup
        self.samples = samples

    def fit(self, records: pd.DataFrame) -> None:
        _check_training(records)
        if records.empty:
            raise ValueError("empty T3")
        values = records["position"].to_numpy(dtype=float)
        if not (np.abs(values) <= 2).all():
            raise ValueError("position must be in [-2, 2]")
        days, time = np.unique(
            [date.fromisoformat(d).toordinal() for d in records["date"]],
            return_inverse=True,
        )
        axis = records["axis"].to_numpy(dtype=int) - 1
        sampler = MCMC(
            NUTS(_walk),
            num_warmup=self.warmup,
            num_samples=self.samples,
            progress_bar=False,
        )
        sampler.run(
            random.PRNGKey(self.seed),
            jnp.asarray(time),
            jnp.asarray(axis),
            jnp.asarray(values),
            jnp.asarray(np.diff(days) / 365.25),
        )
        self.draws = np.asarray(sampler.get_samples()["position"])
        self.divergences = int(sampler.get_extra_fields()["diverging"].sum())
        self.days = days
        # Zero drift keeps the forecast mean constant at all future horizons.
        means = self.draws[:, -1].mean(axis=0)
        self.forecasts = {
            int(i) + 1: int(np.clip(np.rint(means[i]), -2, 2)) for i in np.unique(axis)
        }

    def predict(self, questions: pd.DataFrame) -> list[int | None]:
        return [self.forecasts.get(self.topic_axes.get(t)) for t in questions["topic"]]

    def plot(self, path):
        """Save posterior means and pointwise 90% credible intervals."""
        from matplotlib.figure import Figure

        dates = [date.fromordinal(int(day)) for day in self.days]
        lower, upper = np.quantile(self.draws, [0.05, 0.95], axis=0)
        mean = self.draws.mean(axis=0)
        fig = Figure(figsize=(9, 5), layout="constrained")
        panels = fig.subplots(2, sharex=True)
        for i, (panel, label) in enumerate(zip(panels, ("Policy", "Industry"))):
            panel.axhline(0, color="0.7", lw=0.8)
            panel.fill_between(dates, lower[:, i], upper[:, i], alpha=0.25)
            panel.plot(dates, mean[:, i], marker=".", lw=1.6)
            panel.set_ylabel(label)
        fig.suptitle(
            "Training stance trajectory · posterior mean and 90% credible band"
        )
        panels[-1].set_xlabel("Episode date")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)


if __name__ == "__main__":
    fixture = Path("data/fixtures/dynamic")
    twin = DynamicTwin(pd.read_csv(fixture / "topic_axes.csv"))
    twin.fit(pd.read_csv(fixture / "t3.csv"))
    twin.plot("runs/dynamic/trajectory.png")
    print(f"Synthetic axis forecasts {twin.forecasts}, divergences {twin.divergences}")
