"""Train-only host question evaluation. One unit of mass per question."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .score import check_candidates, cluster_weights


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_train(inputs, tables, audit):
    """Join only frozen training IDs. Never use answer-derived topics or T4."""
    rules = yaml.safe_load(audit.read_text())
    if sha(tables / "splits.json") != rules["split_sha256"]:
        raise ValueError("split checksum mismatch")
    split = json.loads((tables / "splits.json").read_bytes())
    train = set(split["train"])
    dates = (
        pd.read_csv(tables / "manifest.csv").set_index("id", verify_integrity=True).date
    )
    dates = dates.loc[sorted(train)]
    q = pd.read_parquet(inputs)
    y = pd.read_parquet(tables / "host_labels.parquet")
    keys = ["question_id", "episode_id", "date", "attribution_method"]
    if (
        train.intersection(split["held_out"])
        or not q.question_id.is_unique
        or not y.source_id.is_unique
        or set(q.question_id) != set(y.question_id)
        or not y.stance.isin(range(-2, 3)).all()
        or not y.sign.eq(np.sign(y.stance)).all()
        or any(
            t[keys].isna().any().any() or not t.episode_id.map(dates).eq(t.date).all()
            for t in (q, y)
        )
    ):
        raise ValueError("invalid frozen train IDs, dates or labels")
    excluded = set(rules["exclude_questions"])
    if not excluded.issubset(q.question_id):
        raise ValueError("unknown excluded question")
    eligible = pd.read_csv(
        tables / "audit-eligible-train-host-v1.csv", usecols=["source_id"]
    ).source_id
    if not eligible.is_unique or set(eligible) != set(
        y.loc[~y.question_id.isin(excluded), "source_id"]
    ):
        raise ValueError("audit inclusion list disagrees with scope")
    q = q[keys + ["masked_question", "topic", "target"]]
    if q.isna().any().any():
        raise ValueError("incomplete question")
    rows = q.merge(
        y[keys + ["source_id", "stance", "sign"]], on=keys, validate="one_to_many"
    )
    if len(rows) != len(y):
        raise ValueError("host metadata mismatch")
    rows = rows.loc[rows.source_id.isin(eligible)].sort_values("date", kind="stable")
    rows["weight"] = 1 / rows.groupby("question_id").source_id.transform("size")
    return rows.reset_index(drop=True)


def _stats(rows, weights):
    y = rows.sign.to_numpy()
    p = rows.p_neg.to_numpy()
    pred = rows.pred_sign.to_numpy()
    if (
        not np.isfinite(p).all()
        or not ((0 <= p) & (p <= 1)).all()
        or not np.isin(pred, [-1, 0, 1, 3]).all()
    ):
        raise ValueError("invalid P(neg) or sign prediction")
    truth = y < 0
    w = weights / weights.sum(axis=1, keepdims=True)
    scores = {
        "log_loss": w @ -np.log(np.maximum(np.where(truth, p, 1 - p), 1e-15)),
        "brier": w @ ((truth - p) ** 2),
        "coverage": w @ (pred != 3),
        "accuracy": w @ (pred == y),
    }
    # Abstention (3) contributes a false negative to its true class.
    recall, f1, active = [], [], []
    for label in (-1, 0, 1):
        mass = w @ (y == label)
        called = w @ (pred == label)
        correct = w @ ((y == label) & (pred == label))
        recall.append(correct / np.where(mass > 0, mass, 1))
        f1.append(2 * correct / np.where(mass + called > 0, mass + called, 1))
        active.append(mass > 0)
    scores["balanced_accuracy"] = np.sum(recall, axis=0) / np.sum(active, axis=0)
    scores["sign_macro_f1"] = np.mean(f1, axis=0)
    # Secondary, forced five-class forecasts do not benefit from abstention.
    gold = rows.stance.to_numpy()
    five = rows.pred_stance.to_numpy()
    if not np.isin(five, range(-2, 3)).all():
        raise ValueError("invalid five-class forecast")
    scores["mae"] = w @ np.abs(five - gold)
    observed = w @ ((five - gold) ** 2)
    expected = w @ (five**2 + gold**2) - 2 * (w @ five) * (w @ gold)
    scores["qwk"] = 1 - np.divide(
        observed, expected, out=np.full_like(observed, np.nan), where=expected > 1e-12
    )
    five_f1 = []
    for level in range(-2, 3):
        denom = w @ (gold == level) + w @ (five == level)
        five_f1.append(
            2
            * (w @ ((gold == level) & (five == level)))
            / np.where(denom > 0, denom, 1)
        )
    scores["five_macro_f1"] = np.mean(five_f1, axis=0)
    return scores


def evaluate_predictions(rows, *, draws=1000, seed=0):
    """Shared whole-episode multiplicities and delete-one-episode sensitivity."""
    check_candidates(rows.model.unique())
    parts = {m: g.sort_values("source_id") for m, g in rows.groupby("model")}
    ref = parts["drift"]
    key = ["source_id", "episode_id", "question_id", "sign", "stance", "weight"]
    if not ref.source_id.is_unique or ref.episode_id.nunique() < 2:
        raise ValueError("need unique records from at least two episodes")
    ids = ref.episode_id.to_numpy()
    episodes = np.unique(ids)
    weights = (
        np.vstack(
            [
                np.ones(len(ids)),
                cluster_weights(ids, draws, seed),
                ids[None, :] != episodes[:, None],
            ]
        )
        * ref.weight.to_numpy()
    )
    stats = {}
    for model, g in parts.items():
        if not g[key].reset_index(drop=True).equals(ref[key].reset_index(drop=True)):
            raise ValueError("unpaired episode predictions")
        stats[model] = _stats(g, weights)
    result = []
    omitted = []
    for metrics in stats.values():
        for loss in ("log_loss", "brier"):
            baseline = stats["drift"][loss]
            metrics[loss + "_skill"] = 1 - np.divide(
                metrics[loss],
                baseline,
                out=np.full_like(baseline, np.nan),
                where=baseline > 0,
            )
    for model, metrics in stats.items():
        for name, values in metrics.items():
            delta = values - stats["drift"][name]
            paired = delta[1 : draws + 1]
            finite = paired[np.isfinite(paired)]
            low, high = (
                np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
            )
            result.append(
                {
                    "model": model,
                    "metric": name,
                    "score": values[0],
                    "delta": delta[0],
                    "low": low,
                    "high": high,
                    "valid_draws": len(finite),
                }
            )
            for ep, val, diff in zip(
                episodes, values[draws + 1 :], delta[draws + 1 :], strict=True
            ):
                omitted.append(
                    {
                        "model": model,
                        "metric": name,
                        "omitted_episode": ep,
                        "score": val,
                        "delta": diff,
                    }
                )
    return pd.DataFrame(result), pd.DataFrame(omitted)
