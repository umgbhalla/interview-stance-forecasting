"""TRAIN-only diagnostics for one known person's response to a new question."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .cv import folds
from .score import cluster_weights

BINS = ["0", "1–2", "3–4", "5+"]


def _train(rows):
    if (
        rows.empty
        or "split" not in rows
        or not rows["split"].eq("train").all()
        or rows["split"].isna().any()
    ):
        raise ValueError("Require explicit TRAIN rows")


def _interval(values, clusters):
    valid = values[np.isfinite(values)]
    if clusters < 2 or not len(valid):
        return np.nan, np.nan
    return tuple(np.quantile(valid, [0.025, 0.975]))


def cold_start(rows, forecasts, *, key="topic", draws=1000, seed=0):
    """Rebuild each outer prefix. Do not update history inside validation."""
    _train(rows)
    if key not in ("topic", "item_id") or not rows.source_id.is_unique:
        raise ValueError("Expected a topic or canonical item and distinct sources")
    if (
        forecasts.empty
        or forecasts.model.isna().any()
        or not rows.sign.isin([-1, 0, 1]).all()
        or rows.groupby("episode_id").tour_id.nunique().gt(1).any()
        or rows.groupby("question_id").episode_id.nunique().gt(1).any()
    ):
        raise ValueError("Invalid source scope or predictions")
    if key == "item_id":
        rows = rows.assign(item_id=rows.item_id.where(rows.match_type.eq("SAME_ITEM")))
    if rows.groupby("question_id")[key].nunique(dropna=False).gt(1).any():
        raise ValueError("Ambiguous question identity")
    parts = []
    for fold, (fit, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        counts = fit.groupby(key).question_id.nunique()
        n = valid[key].map(counts).fillna(0).where(valid[key].notna())
        parts.append(
            valid[["source_id", "question_id", "episode_id", "tour_id", "sign"]].assign(
                fold=fold,
                fit_end=fit.date.max(),
                prior=n,
                weight=1 / valid.groupby("question_id").source_id.transform("size"),
            )
        )
    ref = pd.concat(parts, ignore_index=True)
    keys = [
        "source_id",
        "question_id",
        "episode_id",
        "tour_id",
        "sign",
        "fold",
        "fit_end",
    ]
    out = []
    for model, p in forecasts.groupby("model"):
        if p.source_id.duplicated().any() or len(p) != len(ref):
            raise ValueError("Unpaired outer predictions")
        data = ref.merge(
            p[keys + ["p_neg"]], on=keys, how="left", validate="one_to_one"
        )
        if (
            not data.p_neg.between(0, 1).all()
            or data.tour_id.isna().any()
            or data.groupby("question_id").p_neg.nunique().gt(1).any()
        ):
            raise ValueError("Wrong outer keys or probabilities")
        truth = np.where(data.sign < 0, data.p_neg, 1 - data.p_neg)
        data["loss"] = -np.log(np.maximum(truth, 1e-15))
        bucket = pd.cut(data.prior, [-1, 0, 2, 4, np.inf], labels=BINS)
        for label in BINS + ["unresolved"]:
            g = data.loc[bucket.isna() if label == "unresolved" else bucket == label]
            nt = g.tour_id.nunique()
            mean = low = high = np.nan
            if len(g):
                mean = np.average(g.loss, weights=g.weight)
                w = cluster_weights(g.tour_id, draws, seed) * g.weight.to_numpy()
                low, high = _interval((w @ g.loss.to_numpy()) / w.sum(axis=1), nt)
            out.append(
                (
                    model,
                    key,
                    label,
                    len(g),
                    g.question_id.nunique(),
                    nt,
                    mean,
                    low,
                    high,
                )
            )
    return pd.DataFrame(
        out,
        columns=[
            "model",
            "key",
            "prior",
            "answers",
            "questions",
            "tours",
            "log_loss",
            "low",
            "high",
        ],
    )


def observations(rows):
    """Return one consistent canonical sign per item and episode plus conflicts."""
    _train(rows)
    fields = [
        "item_id",
        "episode_id",
        "appearance_id",
        "tour_id",
        "date",
        "medium",
        "sign",
        "polarity",
    ]
    x = rows.loc[
        rows["mode"].eq("own") & rows.match_type.eq("SAME_ITEM"), fields
    ].copy()
    x["date"] = pd.to_datetime(x.date, utc=True).dt.normalize()
    if (
        x.isna().any().any()
        or not x.sign.isin([-1, 0, 1]).all()
        or not x.polarity.isin([-1, 1]).all()
        or x.groupby("episode_id")[["appearance_id", "tour_id", "date", "medium"]]
        .nunique()
        .gt(1)
        .any()
        .any()
        or x.groupby("appearance_id").episode_id.nunique().gt(1).any()
    ):
        raise ValueError("Need deduplicated TRAIN appearances and directed signs")
    x["sign"] = x.sign.astype(int) * x.pop("polarity").astype(int)
    by = x.groupby(["item_id", "episode_id"])
    conflict = by.sign.transform("nunique") > 1
    return x[~conflict].drop_duplicates(["item_id", "episode_id"]), int(
        (by.sign.nunique() > 1).sum()
    )


def variance_components(rows):
    """Nonnegative variance components via pairwise half-squared differences."""
    x, conflicts = observations(rows)
    i, j = np.triu_indices(len(x), 1)
    names = ["item_id", "episode_id", "medium"]
    # Each independent random effect contributes its variance iff levels differ.
    design = np.column_stack(
        [x[c].to_numpy()[i] != x[c].to_numpy()[j] for c in names] + [np.ones(len(i))]
    )
    if len(i) < 4 or np.linalg.matrix_rank(design) < 4:
        raise ValueError("Unidentifiable item, episode, medium and residual components")
    y = x.sign.to_numpy(dtype=float)
    components, _ = nnls(design, 0.5 * (y[i] - y[j]) ** 2)
    return pd.DataFrame(
        {
            "component": [*names, "residual"],
            "variance": components,
            "share": components / components.sum() if components.sum() > 0 else np.nan,
            "conflicts": conflicts,
        }
    )


def _agreement(pairs, draws, seed):
    a = pairs.sign_early.to_numpy()
    b = pairs.sign_late.to_numpy()
    w = np.vstack([np.ones(len(a)), cluster_weights(pairs.tour_id, draws, seed)])
    w /= w.sum(axis=1, keepdims=True)
    agree = w @ (a == b)
    chance = sum((w @ (a == s)) * (w @ (b == s)) for s in (-1, 0, 1))
    kappa = np.divide(
        agree - chance,
        1 - chance,
        out=np.full_like(agree, np.nan),
        where=chance < 1 - 1e-12,
    )
    return w, agree, kappa


class NoRetestPairs(ValueError):
    """No independent canonical repeats meet the time and tour criteria."""


def retest(rows, calls=None, *, draws=1000, seed=0):
    """Own-mode retest. Optional forced canonical sign per model, item, episode."""
    x, conflicts = observations(rows)
    pairs = x.merge(x, on=["tour_id", "item_id"], suffixes=("_early", "_late"))
    gap = (pairs.date_late - pairs.date_early).dt.days
    pairs = pairs.loc[
        gap.between(1, 60) & pairs.appearance_id_early.ne(pairs.appearance_id_late)
    ].copy()
    if pairs.empty:
        raise NoRetestPairs("No independent retest pairs within 60 days")
    results = []

    def add(name, group):
        nt = group.tour_id.nunique()
        w, agreement, kappa = _agreement(group, draws, seed)
        result = {
            "model": name,
            "pairs": len(group),
            "tours": nt,
            "conflicts": conflicts,
        }
        metrics = {"agreement": agreement, "kappa": kappa}
        if name != "retest":
            accuracy = w @ (group.forced_sign == group.sign_late).to_numpy()
            metrics["accuracy"] = accuracy
            metrics["ceiling_share"] = np.divide(
                accuracy,
                agreement,
                out=np.full_like(accuracy, np.nan),
                where=agreement > 0,
            )
        for key, values in metrics.items():
            result[key] = values[0]
            result[key + "_low"], result[key + "_high"] = _interval(values[1:], nt)
        results.append(result)

    add("retest", pairs)
    if calls is not None:
        _train(calls)
        keys = ["episode_id", "item_id"]
        if (
            calls.duplicated(["model", *keys]).any()
            or not calls.forced_sign.isin([-1, 0, 1]).all()
        ):
            raise ValueError(
                "Require one canonical forced sign per model and item-episode"
            )
        for name, g in calls.groupby("model"):
            matched = pairs.merge(
                g[keys + ["forced_sign"]],
                left_on=["episode_id_late", "item_id"],
                right_on=keys,
                validate="many_to_one",
            )
            if not matched.empty:
                add(name, matched)
    return pd.DataFrame(results)
