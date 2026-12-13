"""Reproduce P3 on the four public TRAIN folds and freeze a Platt link."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import expit, logit

from .dynamic_paths import p3
from .host_eval import sha
from .origins import TRAIN_STARTS
from .paths import loss

ROOT = Path(__file__).resolve().parents[2] / "reports"
FOLDS = ROOT / "benchmark/train-folds.csv"
FOLD_SHA = "5f8e035377d9e7c6e8bb9f00fd8dd94474079641729f9ed9f48b3470714e0210"


def train_rows(folder):
    pins = {
        name: digest
        for digest, name in (
            line.split()
            for line in (ROOT / "public-v2/SHA256SUMS").read_text().splitlines()
        )
    }

    def read(name, cols):
        path = folder / f"{name}-train.csv"
        if sha(path) != pins[path.name]:
            raise ValueError("Changed public TRAIN input")
        return pd.read_csv(path, usecols=cols)

    if sha(FOLDS) != FOLD_SHA:
        raise ValueError("Changed TRAIN membership")
    keys = ["episode_id", "appearance_id", "date"]
    x = read(
        "labels",
        [
            *keys,
            "question_id",
            "stance_id",
            "sign",
            "host_topic_code",
            "host_parent_code",
        ],
    )
    x = x.merge(
        pd.read_csv(FOLDS), on="question_id", how="left", validate="many_to_one"
    )
    x = x.merge(
        read("occasion", [*keys, "occasion"]),
        on=keys,
        how="left",
        validate="many_to_one",
    )
    if x.isna().any().any() or x.question_id.nunique() != 347:
        raise ValueError("Incomplete TRAIN membership")
    x = x.loc[x.fold >= 0].copy()
    if (
        not x.fold.eq(sum(x.date.ge(d).astype(int) for d in TRAIN_STARTS)).all()
        or len(x) != 654
        or x.question_id.nunique() != 336
    ):
        raise ValueError("Inconsistent TRAIN fold")
    missing = x.host_parent_code.str.startswith(("N", "X"))
    x["ref_topic_parent"] = x.host_parent_code.mask(missing, "missing")
    x["ref_topic_leaf"] = x.host_topic_code.mask(missing, "missing")
    x["weight"] = 1 / x.groupby("question_id").stance_id.transform("size")
    x["episode_id"] = x.appearance_id
    return (
        x.assign(split="train")
        .sort_values(["date", "question_id", "stance_id"])
        .reset_index(drop=True)
    )


def forecast(rows):
    if not rows.split.eq("train").all():
        raise ValueError("TRAIN only")
    result = []
    for fold in range(1, 5):
        fit = rows[rows.fold < fold]
        test = rows[rows.fold == fold]
        cols = [
            "question_id",
            "date",
            "episode_id",
            "ref_topic_parent",
            "ref_topic_leaf",
            "occasion",
        ]
        result.append(test.assign(p_neg=p3(fit, test[cols])))
    return pd.concat(result, ignore_index=True)


def fit_platt(rows):
    if not rows.split.eq("train").all() or not rows.fold.isin(range(1, 5)).all():
        raise ValueError("Held-out TRAIN predictions required")
    x = np.column_stack([np.ones(len(rows)), logit(rows.p_neg)])
    y = rows.sign.lt(0).to_numpy(dtype=float)
    w = rows.weight.to_numpy()

    def gradient(b):
        return x.T @ (w * (expit(x @ b) - y))

    fit = root(gradient, [0.0, 1.0])
    if (
        not fit.success
        or not np.isfinite(fit.x).all()
        or np.max(np.abs(gradient(fit.x))) > 1e-8
    ):
        raise ValueError("Platt fit failed")
    return dict(zip(("intercept", "slope"), fit.x.tolist(), strict=True))


def calibrate(prob, params):
    return expit(params["intercept"] + params["slope"] * logit(prob))


def freeze(folder):
    pred = forecast(train_rows(folder))
    expected = (
        pd.read_csv(ROOT / "train/framing/scores.csv", dtype={"fold": str})
        .query("path=='P3'")
        .set_index("fold")
    )
    for name, block in [("pooled", pred), *pred.groupby("fold")]:
        value = np.average(loss(block.sign, block.p_neg), weights=block.weight)
        if abs(value - expected.loc[str(name), "log_loss"]) > 1e-12:
            raise ValueError("P3 parity failed")
    return {
        **fit_platt(pred),
        "questions": pred.question_id.nunique(),
        "stances": len(pred),
        "appearances": pred.appearance_id.nunique(),
        "folds_sha256": FOLD_SHA,
        "code_sha256": sha(Path(__file__)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(freeze(parser.parse_args().folder), sort_keys=True, indent=2))
