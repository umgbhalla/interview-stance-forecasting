"""P3 topic-by-occasion partial pooling and P4 topic-specific logit walks."""

import numpy as np
import pandas as pd

from .drift import _days
from .negativity import HierarchicalNegativity, _predict_logistic


def _design(frame, *, walk):
    """Allowlist only pre-answer fields. Missing leaf means parent-only."""
    days = _days(frame)
    parent = frame["ref_topic_parent"].astype("string").str.strip()
    leaf = (
        frame["ref_topic_leaf" if "ref_topic_leaf" in frame else "topic"]
        .astype("string")
        .str.strip()
    )
    if (
        frame.episode_id.isna().any()
        or parent.fillna("").eq("").any()
        or pd.Series(days).groupby(frame.episode_id.to_numpy()).nunique().gt(1).any()
    ):
        raise ValueError("expected a parent and dated episodes")
    leaf = leaf.where(leaf.fillna("").ne(""), parent)
    design = pd.DataFrame({"parent": parent, "leaf": leaf, "day": days})
    if not walk:
        occasion = frame.occasion.astype("string").str.strip()
        design["occasion"] = occasion.where(occasion.fillna("").ne(""), "other_unknown")
    return design.reset_index(drop=True)


def _kernel(train, query, *, walk):
    """Prior cross-covariance and marginal variance without a query square."""
    parent = np.equal.outer(query.parent.to_numpy(), train.parent.to_numpy())
    child = query.leaf.ne(query.parent).to_numpy(dtype=bool)
    leaf = (
        parent
        & child[:, None]
        & np.equal.outer(query.leaf.to_numpy(), train.leaf.to_numpy())
    )
    cov = 1.5**2 + 0.75**2 * parent + 0.5**2 * leaf
    diag = 1.5**2 + 0.75**2 + 0.5**2 * child
    if walk:
        # Independent increments share exactly the time up to the earlier date.
        origin = train.day.min()
        age = (query.day.to_numpy() - origin) / 365.25
        shared = np.minimum.outer(age, (train.day.to_numpy() - origin) / 365.25)
        cov += shared * (0.25**2 * parent + 0.35**2 * leaf)
        diag += age * (0.25**2 + 0.35**2 * child)
    else:
        same = np.equal.outer(query.occasion.to_numpy(), train.occasion.to_numpy())
        cov += same * (0.5**2 + 0.5**2 * parent + 0.35**2 * leaf)
        diag += 0.5**2 + 0.5**2 + 0.35**2 * child
    return cov, diag


def _forecast(fit, queries, *, walk):
    if "split" in fit and not fit.split.isin(["train"]).all():
        raise ValueError("fit requires TRAIN data")
    if fit.empty:
        return np.full(len(queries), 1 / 3)
    if queries.empty:
        return np.empty(0)
    train = _design(fit, walk=walk)
    query = _design(queries, walk=walk)
    if (
        train.day.max() >= query.day.min()
        or queries.episode_id.isin(fit.episode_id).any()
        or (
            "question_id" in fit
            and "question_id" in queries
            and queries.question_id.isin(fit.question_id).any()
        )
    ):
        raise ValueError(
            "expected strictly earlier disjoint training episodes and questions"
        )
    weights = fit.weight.to_numpy(dtype=float) if "weight" in fit else np.ones(len(fit))
    if (
        not fit.sign.isin([-1, 0, 1]).all()
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("expected signs and finite positive weights")

    # Aggregate sufficient statistics at identical latent logits. Reduces the
    # size of the Laplace solve without changing the weighted likelihood.
    if not walk:
        train = train.drop(columns="day")
    cells = (
        train.assign(mass=weights, negative=weights * fit.sign.lt(0).to_numpy())
        .groupby(list(train.columns), as_index=False)[["mass", "negative"]]
        .sum()
    )
    kernel, _ = _kernel(cells, cells, walk=walk)
    y = (cells.negative / cells.mass).to_numpy()
    _, alpha, system = HierarchicalNegativity._laplace(kernel, y, cells.mass.to_numpy())
    cross, variance = _kernel(cells, query, walk=walk)
    return _predict_logistic(cross, variance, alpha, system)


def p3(fit, queries):
    """Return one posterior P(negative) per query, pooling by topic and occasion."""
    return _forecast(fit, queries, walk=False)


def p4(fit, queries):
    """Return one posterior P(negative) per query with calendar-time topic drift."""
    return _forecast(fit, queries, walk=True)
