"""One paired comparison per e989bb5. No IO, tuning or model selection."""

from datetime import date

import numpy as np
import pandas as pd

from .dynamic_paths import p3
from .paths import loss
from .score import cluster_weights

WINDOWS = ("W_A", "W_B")
KEYS = ["window", "episode_id", "appearance_id", "date", "question_id", "source_id"]
LABELS = [
    *KEYS,
    "stance_id",
    "sign",
    "split",
    "accepted",
    "off_target",
    "status",
    "topic_excluded",
    "model_eligible",
    "confidence",
]


def require(value, reason):
    if not value:
        raise ValueError(reason)


def questions(coverage, topics, occasion):
    links = []
    for entry in coverage:
        day = date.fromisoformat(entry["date"])
        require(
            day >= date(2025, 4, 17)
            and entry["window"] == ("W_A" if day.year == 2025 else "W_B"),
            "Window date mismatch",
        )
        if entry["status"] != "paired":
            require(not entry["links"], "Links on unpaired source")
            continue
        require(
            entry["appearance_id"] and entry["links"], "Missing appearance or links"
        )
        for link in entry["links"]:
            links.append(
                {
                    **{k: entry[k] for k in KEYS[:4]},
                    "question_id": link["question_id"],
                    "source_id": link["turn_id"],
                }
            )
    q = pd.DataFrame(links)
    require(
        q.source_id.is_unique and q.question_id.is_unique and not q.isna().any().any(),
        "Duplicate or missing link",
    )
    require(
        q.groupby("appearance_id").date.nunique().eq(1).all(), "Appearance spans dates"
    )
    require(set(topics.question_id) == set(q.question_id), "Question coverage mismatch")
    q = q.merge(
        topics[["question_id", "parent_code", "topic_code"]],
        on="question_id",
        validate="one_to_one",
    )
    q = q.merge(
        occasion[["appearance_id", "date", "occasion"]],
        on=["appearance_id", "date"],
        how="left",
        validate="many_to_one",
    )
    require(
        not q.isna().any().any() and q.occasion.str.strip().ne("").all(),
        "Missing pre-answer features",
    )
    unknown = q.parent_code.str.startswith(("N", "X"))
    q["ref_topic_parent"] = q.parent_code.mask(unknown, "missing")
    q["ref_topic_leaf"] = q.topic_code.mask(unknown, "missing")
    return q.sort_values(["date", "question_id"]).reset_index(drop=True)


def forecast(train, q):
    features = q[
        [
            "date",
            "appearance_id",
            "question_id",
            "ref_topic_parent",
            "ref_topic_leaf",
            "occasion",
        ]
    ].rename(columns={"appearance_id": "episode_id"})
    result = q[KEYS].copy()
    result["M0"] = 1 / 3
    result["M1"] = p3(train, features)
    require(
        np.isfinite(result.M1).all() and result.M1.between(0, 1).all(),
        "Invalid forecast",
    )
    return result


def align(pred, labels):
    x = labels[LABELS].copy()
    require(
        not x.drop(columns=["sign", "confidence"]).isna().any().any(),
        "Missing label metadata",
    )
    require(
        x.stance_id.is_unique and x.split.eq(x.window).all(),
        "Duplicate stance or split mismatch",
    )
    keep = (
        x.accepted
        & ~x.off_target
        & ~x.topic_excluded
        & x.status.eq("resolved")
        & x.sign.notna()
    )
    require(keep.eq(x.model_eligible).all(), "Eligibility mismatch")
    require(
        x.loc[keep, "sign"].isin([-1, 0, 1]).all()
        and x.loc[keep, "confidence"].isin(["weak", "strong"]).all(),
        "Invalid eligible label",
    )
    require(
        pred.question_id.is_unique and pred.source_id.is_unique, "Forecasts not unique"
    )
    require(
        np.isfinite(pred[["M0", "M1"]]).all().all()
        and pred.M0.eq(1 / 3).all()
        and pred.M1.between(0, 1).all(),
        "Invalid model probabilities",
    )
    joined = x.merge(pred, on=KEYS, how="left", validate="many_to_one", indicator=True)
    require(joined._merge.eq("both").all(), "Label lacks a forecast")
    retained = joined[joined.model_eligible].copy()
    retained["weight"] = 1 / retained.groupby("question_id").stance_id.transform("size")
    require(
        np.allclose(retained.groupby("question_id").weight.sum(), 1),
        "Question mass mismatch",
    )
    return retained


def summary(rows):
    result = {
        "stances": len(rows),
        "questions": rows.question_id.nunique(),
        "appearances": rows.appearance_id.nunique(),
        "interval": None,
    }
    if rows.empty:
        return result
    y = rows.sign.to_numpy(dtype=int) < 0
    w = rows.weight.to_numpy()
    losses = {}
    for name in ("M0", "M1"):
        p = rows[name].to_numpy()
        losses[name] = loss(rows.sign, p)
        bins = np.minimum((p * 10).astype(int), 9)
        result[name] = {
            "log_loss": float(np.average(losses[name], weights=w)),
            "brier": float(np.average((p - y) ** 2, weights=w)),
            "ece": float(abs(np.bincount(bins, weights=w * (p - y))).sum() / w.sum()),
        }
    diff = losses["M1"] - losses["M0"]
    result["delta"] = float(np.average(diff, weights=w))
    if result["appearances"] >= 2:
        draws = cluster_weights(rows.appearance_id, draws=1000, seed=0) * w
        result["interval"] = np.quantile(
            (draws @ diff) / draws.sum(axis=1), [0.025, 0.975]
        ).tolist()
    return result


def evaluate(rows):
    report = {k: summary(rows[rows.window.eq(k)]) for k in WINDOWS}
    pooled = report["pooled"] = summary(rows)
    ci = pooled["interval"]
    report["decision"] = (
        "M1 better"
        if ci and ci[1] < 0
        else "M0 favored"
        if ci and ci[0] > 0
        else "no demonstrated superiority"
    )
    return report
