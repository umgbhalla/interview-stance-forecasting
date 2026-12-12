"""Prospective paired Brier-skill sensitivity. No held-out inputs."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit, roots_hermitenorm

PREVALENCE = 0.05
ICC = 0.10
RHO = 0.5
BASE = 0.5
SEED = 20261212
TRIALS = 10000
SCENARIOS = {
    "caption-heavy": (1,) * 8 + (8, 8),
    "sparse": (1,) * 10,
    "dense": (8,) * 10,
}


def _risk(d):
    # X | Y ~ N(d * Y, 1). The Bayes forecast is sigmoid(logit(p)+d*X-d²/2).
    z, weights = roots_hermitenorm(128)
    p = PREVALENCE
    low = expit(logit(p) + d * z - d**2 / 2)
    high = expit(logit(p) + d * z + d**2 / 2)
    return np.average((1 - p) * low**2 + p * (1 - high) ** 2, weights=weights)


def separation(skill):
    """Calibrate the population risk ratio, not the mean of noisy sample ratios."""
    if not 0 <= skill <= 1:
        raise ValueError("skill must be in [0, 1]")
    if skill == 1:
        return np.inf
    target = _risk(BASE) * (1 - skill)
    return brentq(lambda d: _risk(d) - target, BASE, 20)


def swap_pvalues(gains):
    """Two-sided exact episode swaps. Count a pattern and its inverse once."""
    patterns = np.array([(1, *v) for v in product((-1, 1), repeat=gains.shape[1] - 1)])
    observed = np.abs(gains.sum(axis=1))
    null = np.abs(gains @ patterns.T)
    return (null >= observed[:, None] - 1e-12).mean(axis=1)


def simulate(sizes, effects, *, trials=TRIALS, seed=SEED):
    if len(sizes) != 10 or min(sizes) < 1:
        raise ValueError("expected ten nonempty episodes")
    rng = np.random.default_rng(seed)
    concentration = 1 / ICC - 1
    episode_rate = rng.beta(
        PREVALENCE * concentration,
        (1 - PREVALENCE) * concentration,
        (trials, len(sizes)),
    )
    shape = (trials, sum(sizes))
    y = (rng.random(shape) < np.repeat(episode_rate, sizes, axis=1)).astype(float)
    informative = (y.sum(axis=1) > 0) & (y.sum(axis=1) < shape[1])
    z = rng.normal(size=shape)
    other = RHO * z + np.sqrt(1 - RHO**2) * rng.normal(size=shape)

    def loss(d, noise):
        if np.isinf(d):
            return np.zeros_like(y)
        forecast = expit(logit(PREVALENCE) + d * noise + d**2 * (y - 0.5))
        return (forecast - y) ** 2

    baseline = loss(BASE, z)
    starts = np.cumsum((0, *sizes[:-1]))
    rows = []
    for skill in effects:
        gains = np.add.reduceat(
            baseline - loss(separation(skill), other), starts, axis=1
        )
        significant = swap_pvalues(gains) <= 0.05
        rejected = significant & informative
        power = np.mean(rejected & (gains.sum(axis=1) > 0))
        rows.append(
            {
                "skill": skill,
                "power": power,
                "mc_se": np.sqrt(power * (1 - power) / trials),
                "two_sided_rejection": rejected.mean(),
                "unrestricted_power": np.mean(significant & (gains.sum(axis=1) > 0)),
                "no_negatives": (y.sum(axis=1) == 0).mean(),
                "negative_rate": y.mean(),
                "trials": trials,
                "questions": sum(sizes),
            }
        )
    return pd.DataFrame(rows)


def power_grid(reference=0.05):
    # A fixed five-point grid plus a one-point refinement at the first crossing.
    curves = []
    for name, sizes in SCENARIOS.items():
        grid = simulate(sizes, np.arange(21) / 20)
        refine = set()
        for column, target in (
            ("power", 0.5),
            ("power", 0.8),
            ("unrestricted_power", 0.8),
        ):
            hit = grid.loc[grid[column] >= target, "skill"]
            if not hit.empty:
                upper = round(hit.min() * 100)
                refine.update(range(upper - 4, upper))
        if refine:
            grid = pd.concat([grid, simulate(sizes, np.array(sorted(refine)) / 100)])
        if 0 < reference < 1 and not grid.skill.eq(reference).any():
            grid = pd.concat([grid, simulate(sizes, [reference])])
        curves.append(grid.sort_values("skill").assign(scenario=name))
    return pd.concat(curves, ignore_index=True)
