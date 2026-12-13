"""Frozen four-origin TRAIN sensitivity to host question topic resolution."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .host_eval import sha
from .paths import loss
from .score import cluster_weights
from .v1_run import load, run

FINAL = "c4de0193bc117bcafc5c2dd203ecc1c4dcbf3dba11cf46052e3a52b18f33f52b"
BANK = "51ac3eca5b123c83a1ccad17f05f6e50e0d935b204b0c00c3f674540dfd8dad8"


def read_codes(path):
    bank = Path("research/topic_bank.csv")
    if sha(path) != FINAL or sha(bank) != BANK:
        raise ValueError("Unregistered host topic release")
    mapping = {
        t.id: t.parent or t.id
        for t in pd.read_csv(bank, keep_default_na=False).itertuples()
    }
    x = pd.read_json(path).set_index("question_id", verify_integrity=True)
    if len(x) != 347 or not x.topic_code.map(mapping).eq(x.parent_code).all():
        raise ValueError("Inconsistent host code or parent")
    return x.rename(columns={"topic_code": "leaf", "parent_code": "parent"})[
        ["leaf", "parent"]
    ]


def compare(leaf, parent):
    keys = ["fold", "path", "source_id"]
    a, b = (
        t.set_index(keys, verify_integrity=True).sort_index() for t in (leaf, parent)
    )
    fixed = ["episode_id", "question_id", "tour_id", "weight", "sign", "fit_end"]
    if not a[fixed].equals(b[fixed]):
        raise ValueError("Resolution changed evaluation records")
    data = a.reset_index()
    data["delta"] = loss(a.sign, a.p_neg.to_numpy()) - loss(b.sign, b.p_neg.to_numpy())
    results = []
    for fold, block in [("pooled", data), *data.groupby("fold")]:
        for path, g in block.groupby("path"):
            weights = cluster_weights(g.episode_id) * g.weight.to_numpy()
            draws = (weights @ g.delta) / weights.sum(axis=1)
            lo, hi = (
                np.quantile(draws, [0.025, 0.975])
                if g.episode_id.nunique() > 1
                else (np.nan, np.nan)
            )
            results.append(
                {
                    "path": path,
                    "fold": fold,
                    "leaf_minus_parent": np.average(g.delta, weights=g.weight),
                    "low": lo,
                    "high": hi,
                }
            )
    return pd.DataFrame(results)


def replay(scale, occasion, final, out):
    codes = read_codes(final)
    host = Path("data/raw/ben-affleck/host_inputs_v3.parquet")
    members = Path("data/derived/ben-affleck/audit-eligible-train-host-v1.csv")
    rows = load(scale, occasion, host, members, host_codes=codes)
    original = pd.read_parquet(host, columns=["question_id"]).question_id
    overlap = rows[rows.question_id.isin(original)]
    if (
        len(original[original.isin(codes.index)]),
        rows.question_id.nunique(),
        overlap.question_id.nunique(),
    ) != (94, 330, 84):
        raise ValueError("Unexpected host screen")
    out.mkdir(parents=True, exist_ok=False)
    for name, sub in [("full", rows), ("overlap", overlap)]:
        parents = sub.assign(
            ref_topic_leaf=sub.ref_topic_parent, topic=sub.ref_topic_parent
        )
        for level, x in [("leaf", sub), ("parent", parents)]:
            run(x, out / name / level)
        left, right = (
            pd.read_csv(out / name / k / "predictions.csv").query("scope=='full'")
            for k in ("leaf", "parent")
        )
        compare(left, right).to_csv(out / name / "comparison.csv", index=False)
    receipt = {
        "topics": FINAL,
        "bank": BANK,
        "resolution": sha(Path(__file__)),
        "files": {
            str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
