"""Affleck TRAIN-only structured CART and trend forest (#5476)."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from .p7 import history

GRID = {f"P10.{leaf}.{mx}": (leaf, mx) for leaf, mx in product((10, 5), ("sqrt", 0.5))}
CAT = ["ref_topic_parent", "ref_topic_leaf", "occasion", "medium"]
TREND = ["overall_rate", "leaf_rate", "decayed_rate"]


def design(fit, query):
    """Query outcomes never enter the feature table, even across query dates."""
    if not fit.split.eq("train").all() or fit.empty:
        raise ValueError("Expected TRAIN prefix")
    x = query.reset_index(drop=True)
    rates = history(fit, x)[["year", "parent_rate", "overall_rate", "leaf_rate"]]
    past = (
        fit.groupby(["date", "question_id"])
        .sign.agg(lambda v: v.lt(0).mean())
        .reset_index()
    )
    for day, idx in x.groupby("date").groups.items():
        prior = past[past.date < day]
        age = (pd.Timestamp(day) - pd.to_datetime(prior.date)).dt.days
        weights = np.exp2(-age / (5 * 365.25))
        rates.loc[idx, "decayed_rate"] = (weights @ prior.sign + 0.5) / (
            weights.sum() + 1.5
        )
    return pd.concat(
        [pd.get_dummies(x[CAT], prefix_sep="=", dtype=float), rates], axis=1
    )


def inputs(fit, valid):
    if not valid.empty and (
        fit.date.max() >= valid.date.min()
        or valid.episode_id.isin(fit.episode_id).any()
        or valid.question_id.isin(fit.question_id).any()
    ):
        raise ValueError("Require disjoint later questions")
    x = design(fit, fit)
    test = (
        design(fit, valid).reindex(columns=x.columns, fill_value=0.0)
        if len(valid)
        else x.iloc[:0]
    )
    return x, test, fit.sign.lt(0).to_numpy(dtype=int), fit.weight.to_numpy(dtype=float)


def probability(model, test):
    if test.empty:
        return np.empty(0)
    return model.predict_proba(test) @ model.classes_


def cart(batch):
    x, test, y, w = batch
    x = x.drop(columns=TREND)
    model = DecisionTreeClassifier(
        max_depth=3,
        min_weight_fraction_leaf=min(0.5, 20 / w.sum()),
        min_samples_split=len(y) + 1 if w.sum() < 40 else 2,
        random_state=0,
    )
    model.fit(x, y, sample_weight=w)
    tree = model.tree_

    def rules(i, indent):
        if tree.children_left[i] == -1:
            n = tree.weighted_n_node_samples[i]
            return [
                f"{indent}return {tree.value[i, 0] @ model.classes_:.8f}  # n={n:.2f} questions"
            ]
        feature = x.columns[tree.feature[i]]
        return [
            f"{indent}if x[{feature!r}] <= {tree.threshold[i]:.12g}:",
            *rules(tree.children_left[i], indent + "    "),
            f"{indent}else:",
            *rules(tree.children_right[i], indent + "    "),
        ]

    return probability(model, test[x.columns]), "\n".join(rules(0, ""))


def forest(batch, key):
    x, test, y, w = batch
    leaf, mx = GRID[key]
    preds = []
    importance = []
    for seed in range(5):
        model = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=leaf,
            max_features=mx,
            random_state=seed,
            n_jobs=1,
        )
        model.fit(x, y, sample_weight=w)
        preds.append(probability(model, test))
        importance.append(model.feature_importances_)
    imp = pd.Series(np.mean(importance, axis=0), index=x.columns)
    grouped = (
        imp.groupby(lambda name: name.split("=")[0]).sum().sort_values(ascending=False)
    )
    return np.mean(preds, axis=0), grouped.to_dict()
