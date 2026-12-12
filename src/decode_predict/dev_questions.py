"""Offline host-only projection for the provisional 50-passage DEV wiring check."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .host_eval import sha
from .host_features import check_columns
from .transform.tables import embed
from .typed_questions import KEYS, format_code
from .typed_train import PINS

HOSTS = "10426710761cd96c6b85d9a9c6258cf5fb739e79fad6660ac64e5e4a8c55e643"
SPLIT = "e2423bccd6b06b569b778cfa8a8fb0b96ea2465f0df03b6ae37aa897f5a6bb0d"


def project(hosts, review, dev, train, metadata):
    check_columns(hosts, {*KEYS, "source_id", "host_question"})
    check_columns(review, {"question_id", "ref_topic_leaf", "ref_target_type", "basis"})
    if (
        not hosts.source_id.is_unique
        or set(hosts.source_id) != dev
        or not hosts.episode_id.isin(train).all()
        or hosts.isna().any().any()
        or set(hosts.question_id) != set(review.question_id)
        or review.isna().any().any()
    ):
        raise ValueError("Wrong DEV scope")
    bank = pd.read_csv("research/topic_bank.csv", keep_default_na=False)
    parents = {r.id: r.parent or r.id for r in bank.itertuples()}
    rows = hosts.merge(review, on="question_id", validate="one_to_one")
    rows["ref_topic_parent"] = rows.ref_topic_leaf.map(parents)
    if (
        rows.ref_topic_parent.isna().any()
        or not rows.date.eq(rows.episode_id.map(metadata.date)).all()
    ):
        raise ValueError("Unexpected topic or date")
    rows = rows[~rows.ref_topic_parent.str.startswith(("X", "N", "S06"))].copy()
    rows["ref_is_policy"] = rows.ref_topic_parent.str.startswith("P")
    rows["q_format"] = rows.episode_id.map(metadata.title).map(format_code)
    texts = rows.pop("host_question")
    if texts.str.strip().eq("").any():
        raise ValueError("Empty host question")
    rows["q_length"] = texts.str.split().str.len()
    vectors = embed(texts.tolist())
    if vectors.shape != (len(rows), 384) or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
    ):
        raise ValueError("Invalid BGE vectors")
    rows["q_embedding"] = list(vectors)
    return (
        rows.drop(columns=["basis"])
        .sort_values(["date", "question_id"])
        .reset_index(drop=True)
    )


def build(lane):
    path = lane / "runs/turn-dev/dev-host.csv"
    membership = lane / "configs/audits/gold100-split.csv"
    tables = Path("data/derived/ben-affleck")
    if (
        sha(path) != HOSTS
        or sha(membership) != SPLIT
        or sha(tables / "splits.json") != PINS["splits.json"]
    ):
        raise ValueError("Changed DEV inputs")
    ids = pd.read_csv(membership)
    dev = set(ids[ids.split.str.lower() == "dev"].source_id)
    if len(dev) != 50 or not ids.source_id.is_unique:
        raise ValueError("Expected exactly the 50 DEV IDs")
    hosts = pd.read_csv(path)[[*KEYS, "source_id", "host_question"]]
    meta = pd.read_csv(
        tables / "manifest.csv", usecols=["id", "date", "title"]
    ).set_index("id", verify_integrity=True)
    review = pd.read_csv("configs/audits/dev-host-review.csv")
    features = project(
        hosts,
        review,
        dev,
        json.loads((tables / "splits.json").read_text())["train"],
        meta,
    )
    out = tables / "dev-host-features.parquet"
    if out.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(out), features, check_exact=True)
    else:
        features.to_parquet(out, index=False)
    print(out.resolve(), sha(out), len(features), features.date.nunique())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_lane", type=Path)
    build(parser.parse_args().labels_lane)
