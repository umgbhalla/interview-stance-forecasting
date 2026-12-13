"""TRAIN-only consistency on recurring host categories. No canonical-item claim."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .host_eval import sha
from .score import cluster_weights
from .train_calibration import ROOT, train_rows


def questions(folder):
    path = folder / "framing-train.csv"
    if sha(path) != "6c43bf01ba03a85750232b245895ba3de3f19ffa701f32c939597c8445e5e708":
        raise ValueError("Changed TRAIN framing")
    rows = train_rows(folder)
    q = rows.drop_duplicates("question_id")[
        ["question_id", "date", "appearance_id", "ref_topic_leaf"]
    ]
    q = q.merge(
        pd.read_csv(path, usecols=["question_id", "invites"]),
        on="question_id",
        validate="one_to_one",
    )
    parents = pd.read_csv(
        ROOT.parent / "research/topic_bank.csv", usecols=["parent"]
    ).parent.dropna()
    q = q[~q.ref_topic_leaf.isin(["missing", *parents])].copy()
    shares = pd.crosstab(rows.question_id, rows.sign, normalize="index").rename(
        columns={-1: "neg", 0: "zero", 1: "pos"}
    )
    return (
        q.join(shares, on="question_id")
        .sort_values("question_id")
        .reset_index(drop=True)
    )


def pairs(q):
    i, j = np.triu_indices(len(q), 1)
    a, b = q.iloc[i].reset_index(drop=True), q.iloc[j].reset_index(drop=True)
    keep = (
        a.appearance_id.ne(b.appearance_id)
        & a.date.str[:4].ne(b.date.str[:4])
        & a.ref_topic_leaf.eq(b.ref_topic_leaf)
        & a.invites.eq(b.invites)
    )
    return i[keep], j[keep]


def agreement(q, i, j, draws):
    if len(i) == 0:
        return {"pairs": 0}
    signs = q[["neg", "zero", "pos"]].to_numpy()
    same = (signs[i] * signs[j]).sum(axis=1)
    mult = draws[:, i] * draws[:, j]
    valid = mult.sum(axis=1) > 0
    boot = (mult[valid] @ same) / mult[valid].sum(axis=1)
    chance = np.square(np.vstack([signs[i], signs[j]]).mean(axis=0)).sum()
    return {
        "pairs": len(i),
        "questions": len(np.unique(np.r_[i, j])),
        "agreement": same.mean(),
        "interval": np.quantile(boot, [0.025, 0.975]).tolist() if len(boot) else None,
        "valid_draws": len(boot),
        "chance": chance,
        "kappa": (same.mean() - chance) / (1 - chance) if chance < 1 else None,
        "binary_agreement": (
            signs[i, 0] * signs[j, 0] + (1 - signs[i, 0]) * (1 - signs[j, 0])
        ).mean(),
    }


def summarize(folder):
    q = questions(folder)
    i, j = pairs(q)
    keys = pd.DataFrame(
        {
            "question_id_a": q.question_id.to_numpy()[i],
            "question_id_b": q.question_id.to_numpy()[j],
        }
    )
    digest = hashlib.sha256(keys.to_csv(index=False).encode()).hexdigest()
    draws = cluster_weights(q.appearance_id, draws=1000, seed=0)
    unambiguous = q[["neg", "zero", "pos"]].max(axis=1).eq(1).to_numpy()
    clean = unambiguous[i] & unambiguous[j]
    cells = (
        q.iloc[i]
        .groupby(["ref_topic_leaf", "invites"])
        .size()
        .sort_values(ascending=False)
    )
    top = cells.index[0]
    other = ~(q.ref_topic_leaf.eq(top[0]) & q.invites.eq(top[1])).to_numpy()[i]
    return {
        "pair_sha256": digest,
        "eligible": len(q),
        "cells": len(cells),
        "dominant": list(top),
        "dominant_pairs": int(cells.iloc[0]),
        "appearances": q.iloc[np.unique(np.r_[i, j])].appearance_id.nunique(),
        "all": agreement(q, i, j, draws),
        "unanimous": agreement(q, i[clean], j[clean], draws),
        "without_largest": agreement(q, i[other], j[other], draws),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), indent=2, allow_nan=False))
