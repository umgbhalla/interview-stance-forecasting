"""Nested forward comparisons on one frozen TRAIN stratum. No held-out runner."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .cv import folds
from .origins import windows
from .score import cluster_weights

QUERY = [
    "episode_id",
    "question_id",
    "date",
    "tour_id",
    "topic",
    "ref_topic_parent",
    "ref_topic_leaf",
    "occasion",
    "medium",
    "host_stance_prior",
    "q_embedding",
]
FIT = [*QUERY, "sign", "weight"]
FLOORS = ["P0.uniform", "P0.prior", "P0.persistence"]


def check(rows):
    if (
        rows.empty
        or not rows.split.eq("train").all()
        or rows[["split", "source_id", "attribution_method", *FIT]].isna().any().any()
    ):
        raise ValueError("Complete TRAIN rows required")
    if not pd.to_datetime(rows.date).dt.strftime("%Y-%m-%d").eq(rows.date).all():
        raise ValueError("ISO dates required")
    grouped = rows.groupby("question_id")
    if (
        not rows.source_id.is_unique
        or not rows.sign.isin([-1, 0, 1]).all()
        or not np.allclose(rows.weight, 1 / grouped.source_id.transform("size"))
        or grouped[QUERY[:-1]].nunique().gt(1).any().any()
        or rows.groupby("episode_id")[
            ["date", "tour_id", "medium", "attribution_method"]
        ]
        .nunique()
        .gt(1)
        .any()
        .any()
        or not rows.topic.eq(rows.ref_topic_leaf).all()
    ):
        raise ValueError("Inconsistent source, episode or question")
    x = np.stack(rows.q_embedding)
    if (
        x.ndim != 2
        or not np.isfinite(x).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Expected unit question embeddings")
    if not np.array_equal(x, np.stack(grouped.q_embedding.transform("first"))):
        raise ValueError("Repeated question embeddings disagree")


def _features(rows, config, center, scale):
    fields = config["categorical"]
    for row in rows.to_dict("records"):
        features = {"year": (int(row["date"][:4]) - center) / scale}
        for order in range(1, config["interaction_order"] + 1):
            for combo in combinations(fields, order):
                features[repr(tuple((key, row[key]) for key in combo))] = 1.0
        yield features


def predict(fit, query, configs, plugins):
    if (
        not query.question_id.is_unique
        or fit.date.max() >= query.date.min()
        or query.episode_id.isin(fit.episode_id).any()
        or query.question_id.isin(fit.question_id).any()
    ):
        raise ValueError("Require disjoint strictly earlier history")
    if "P5" in plugins:
        if not {"shared_item", "match_type", "item_id"} <= set(fit):
            raise ValueError("P5 requires verified shared items")
        shared = fit.shared_item.eq(True) & fit.match_type.eq("SAME_ITEM")
        if fit.loc[shared, "item_id"].nunique() < max(
            30, configs["P5"]["minimum_shared_items"]
        ):
            raise ValueError("P5 requires 30 verified shared items per prefix")
    fit = fit[FIT].reset_index(drop=True)
    q = query[QUERY].reset_index(drop=True)
    history = (
        fit.sort_values("question_id", kind="stable")
        .drop_duplicates("question_id")
        .copy()
    )
    y = fit.sign.lt(0).astype(int)
    history["neg"] = history.question_id.map(y.groupby(fit.question_id).mean())
    a = configs["P0"]["pseudocount"]
    prior = (history.neg.sum() + a) / (len(history) + 3 * a)
    last = history[history.date == history.groupby("topic").date.transform("max")]
    by_topic = last.groupby("topic").neg.agg(["sum", "size"])
    rates = (by_topic["sum"] + a) / (by_topic["size"] + 3 * a)
    rates = rates.drop("missing", errors="ignore")
    p = {
        "P0.uniform": np.full(len(q), 1 / 3),
        "P0.prior": np.full(len(q), prior),
        "P0.persistence": q.topic.map(rates).fillna(prior).to_numpy(),
    }
    cfg = configs["P1"]
    w = cfg["topic_weight"]
    sim = np.stack(q.q_embedding) @ np.stack(history.q_embedding).T
    score = (1 - w) * sim + w * np.equal.outer(
        q.topic.to_numpy(), history.topic.to_numpy()
    )
    score[q.topic.eq("missing").to_numpy()] = sim[q.topic.eq("missing").to_numpy()]
    order = np.argsort(-score, kind="stable")
    for k in cfg["k"]:
        votes = history.neg.to_numpy()[order[:, :k]]
        a = cfg["pseudocount"]
        p[f"P1.{k}"] = (votes.sum(axis=1) + a) / (votes.shape[1] + 3 * a)
    cfg = configs["P2"]
    year = history.date.str[:4].astype(int)
    args = (cfg, year.mean(), max(year.std(ddof=0), 1.0))
    encoder = DictVectorizer()
    x = encoder.fit_transform(_features(fit[QUERY[:-1]], *args))
    z = encoder.transform(_features(q[QUERY[:-1]], *args))
    for c in cfg["C"]:
        if y.nunique() == 1:
            prob = p["P0.prior"]
        else:
            model = LogisticRegression(
                C=c, solver="lbfgs", max_iter=1000, random_state=0
            )
            model.fit(x, y, sample_weight=fit.weight)
            if model.n_iter_.max() >= model.max_iter:
                raise RuntimeError("P2 failed to converge")
            prob = model.predict_proba(z)[:, 1]
        p[f"P2.{c}"] = prob
    for name, fn in plugins.items():
        prob = np.asarray(fn(fit.copy(), q.copy()), dtype=float)
        if (
            prob.shape != (len(q),)
            or not np.isfinite(prob).all()
            or not ((0 <= prob) & (prob <= 1)).all()
        ):
            raise ValueError(f"Invalid probabilities from {name}")
        p[name] = prob
    return p


def loss(sign, p):
    return -np.log(np.maximum(np.where(np.asarray(sign) < 0, p, 1 - p), 1e-15))


def _forecast(fit, valid, configs, plugins):
    q = valid[QUERY].drop_duplicates("question_id")
    p = predict(fit, q, configs, plugins)
    base = valid[
        ["source_id", "episode_id", "question_id", "tour_id", "sign", "weight"]
    ].copy()
    base["prior_answers"] = (
        valid.topic.map(fit.groupby("topic").question_id.nunique())
        .fillna(0)
        .astype(int)
    )
    base.loc[valid.topic.eq("missing"), "prior_answers"] = -1
    idx = pd.Index(q.question_id).get_indexer(valid.question_id)
    return base.assign(**{name: values[idx] for name, values in p.items()})


def _scores(data, keys):
    return {k: np.average(loss(data.sign, data[k]), weights=data.weight) for k in keys}


def _pick(data, keys):
    scores = _scores(data, keys)
    best = min(keys, key=scores.get)
    weights = cluster_weights(data.episode_id) * data.weight.to_numpy()
    draws = (weights @ loss(data.sign, data[best])) / weights.sum(axis=1)
    cutoff = scores[best] + draws.std(ddof=1)
    return next(k for k in keys if scores[k] <= cutoff)


def _choices(data, groups):
    return {
        name: _pick(data, keys) if len(keys) > 1 else keys[0]
        for name, keys in groups.items()
    }


def _blend(data, choices):
    scores = _scores(data, [*FLOORS, *choices.values()])
    best = min(FLOORS, key=scores.get)
    wins = [key for key in choices.values() if scores[key] < scores[best]]
    if not wins:
        return {best: 1.0}
    weights = softmax([-scores[k] for k in wins])
    return dict(zip(wins, weights.tolist(), strict=True))


def _apply(data, weights):
    return sum(data[k].to_numpy() * w for k, w in weights.items())


def nested(rows, configs, plugins, *, starts=None, pooled=False):
    """Retune each path within each prefix. Return outer decisions only."""
    check(rows)
    if not pooled and (
        rows.medium.nunique() != 1 or rows.attribution_method.nunique() != 1
    ):
        raise ValueError("Stratify by medium and attribution before fitting")
    if not plugins.keys() <= {"P3", "P4", "P5"}:
        raise ValueError("Unexpected path")
    groups = {
        "P1": [f"P1.{k}" for k in configs["P1"]["k"]],
        "P2": [f"P2.{c}" for c in configs["P2"]["C"]],
        **{key: [key] for key in plugins},
    }
    results = []
    decisions = []
    outer = (
        folds(rows, rows.date, min_train_dates=5)
        if starts is None
        else windows(rows, starts)
    )
    for fold, (train, valid) in enumerate(outer, 1):
        if valid.empty or train.date.nunique() < 5:
            decisions.append(
                {
                    "fold": fold,
                    "status": "empty window" if valid.empty else "insufficient prefix",
                }
            )
            continue
        inner = []
        for fit, hold in folds(train, train.date):
            block = _forecast(fit, hold, configs, plugins)
            # Never score a stack on the labels used to set its weights.
            weights = {"P0.prior": 1.0}
            if inner:
                past = pd.concat(inner, ignore_index=True)
                weights = _blend(past, _choices(past, groups))
            block["P6"] = _apply(block, weights)
            inner.append(block)
        history = pd.concat(inner, ignore_index=True)
        choices = _choices(history, groups)
        weights = _blend(history, choices)
        selected = _pick(history, [*FLOORS, *choices.values(), "P6"])
        block = _forecast(train, valid, configs, plugins)
        block["P6"] = _apply(block, weights)
        for name, key in {
            **{k: k for k in FLOORS},
            **choices,
            "P6": "P6",
            "selected": selected,
        }.items():
            results.append(
                block[
                    [
                        "source_id",
                        "episode_id",
                        "question_id",
                        "tour_id",
                        "sign",
                        "weight",
                        "prior_answers",
                    ]
                ].assign(
                    path=name,
                    fold=fold,
                    fit_end=train.date.max(),
                    p_neg=block[key].to_numpy(),
                )
            )
        decisions.append(
            {
                "fold": fold,
                "fit_end": train.date.max(),
                "choices": choices,
                "weights": weights,
                "selected": selected,
            }
        )
    return pd.concat(
        results, ignore_index=True
    ) if results else pd.DataFrame(), decisions
