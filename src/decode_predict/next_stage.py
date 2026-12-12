"""Opt-in TRAIN protocol #4838. Never change the #4756 selection in place."""

from typing import ClassVar

import numpy as np
import pandas as pd

from .cv import folds
from .host_eval import evaluate_predictions
from .host_features import KNN_COLUMNS, knn_negativity
from .primary import (
    GRID,
    KEYS,
    Prefix,
    _check_rows,
    _expand,
    calibrate,
    decide,
)
from .score import cluster_weights

NEIGHBORS = {"knn-10": 10, "knn-5": 5, "knn-3": 3}
ORDER = ("drift", *NEIGHBORS, *GRID)


def b3(fit, queries, k):
    """Only for disjoint chronological prefixes. Each question has unit mass."""
    if not fit.empty and (
        fit.date.max() >= queries.date.min()
        or fit.episode_id.isin(queries.episode_id).any()
        or fit.question_id.isin(queries.question_id).any()
    ):
        raise ValueError("B3 requires disjoint earlier episodes")
    n = min(k, fit.question_id.nunique())
    if not n:
        return np.full((len(queries), 3), 1 / 3)
    q = queries[KNN_COLUMNS]
    history = fit[KNN_COLUMNS]
    rates = np.column_stack(
        [
            knn_negativity(history.assign(sign=np.where(fit.sign == s, -1, 1)), q, k)
            for s in (-1, 0, 1)
        ]
    )
    return (n * rates + 0.5) / (n + 1.5)


class TypedPrefix(Prefix):
    """The v3 replacement for machine question tags, registered in #4916."""

    tags: ClassVar[list[str]] = [
        "q_target_type",
        "ref_topic_parent",
        "topic",
        "q_format",
    ]
    indicator = "ref_is_policy"
    inputs: ClassVar[list[str]] = [*KNN_COLUMNS, *tags, "q_length", indicator]


def _predict(fit, valid):
    q = valid[TypedPrefix.inputs].drop_duplicates("question_id").reset_index(drop=True)
    probabilities, rates = TypedPrefix(fit).forecast(q)
    probabilities.update({name: b3(fit, q, k) for name, k in NEIGHBORS.items()})
    idx = _expand(valid, q)
    return {key: p[idx] for key, p in probabilities.items()}, rates[idx]


def _choose(train):
    parts = []
    forecasts = {key: [] for key in ORDER}
    for fit, valid in folds(train, train.date):
        pred, _ = _predict(fit, valid)
        for key in ORDER:
            forecasts[key].append(pred[key])
        parts.append(valid[KEYS])
    labels = pd.concat(parts, ignore_index=True)
    probabilities = {key: np.vstack(parts) for key, parts in forecasts.items()}
    weights = cluster_weights(labels.episode_id) * labels.weight.to_numpy()
    losses = {}
    for key, p in probabilities.items():
        truth = np.where(labels.sign < 0, p[:, 0], 1 - p[:, 0])
        loss = -np.log(np.maximum(truth, 1e-15))
        draws = (weights @ loss) / weights.sum(axis=1)
        losses[key] = (np.average(loss, weights=labels.weight), draws.std(ddof=1))

    def simplest(keys):
        best = min(keys, key=lambda c: losses[c][0])
        limit = sum(losses[best])
        return next(c for c in keys if losses[c][0] <= limit)

    choices = {
        "drift": "drift",
        "content": simplest(NEIGHBORS),
        "logistic": simplest(GRID),
        "selected": simplest(ORDER),
    }
    return {
        name: calibrate(labels, probabilities[key], key)
        for name, key in choices.items()
    }


def next_cv(rows, tours):
    """Return outer forecasts and paired episode and tour comparisons only."""
    _check_rows(rows)
    if (
        tours[["episode_id", "tour_id"]].isna().any().any()
        or tours.tour_id.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Missing tour ID")
    mapping = tours.set_index("episode_id", verify_integrity=True).tour_id
    if not rows.episode_id.isin(mapping.index).all():
        raise ValueError("Expected a frozen tour assignment for each episode")
    parts = []
    for fold, (fit, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        decisions = _choose(fit)
        probabilities, rates = _predict(fit, valid)
        for model, policy in decisions.items():
            output = decide(policy, probabilities[policy.choice], rates)
            rung = (
                "B6"
                if policy.choice == "drift"
                else "B3"
                if policy.choice in NEIGHBORS
                else "Primary"
            )
            parts.append(
                valid[KEYS]
                .join(output)
                .assign(
                    model=model,
                    rung=rung,
                    fold=fold,
                    fit_end=fit.date.max(),
                    choice=str(policy.choice),
                )
            )
    outer = pd.concat(parts, ignore_index=True)
    outer["tour_id"] = outer.episode_id.map(mapping)
    return outer, comparisons(outer)


def comparisons(outer):
    """Resample intact sets of validation losses, retaining all original weights."""
    results = []
    for unit in ("episode_id", "tour_id"):
        count = outer[unit].nunique()
        if count < 2:
            continue
        # Replace the bootstrap grouping key only after prediction.
        scores, _ = evaluate_predictions(outer.assign(episode_id=outer[unit]))
        results.append(scores.assign(cluster=unit, clusters=count))
    return pd.concat(results, ignore_index=True)
