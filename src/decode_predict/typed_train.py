"""Frozen question-side inputs for #4916. No fitting or label access."""

import numpy as np
import pandas as pd

from .host_eval import sha

PINS = {
    "host_inputs_v3.parquet": "aab7f430a2dfb46613ae64f02deaa694b4cf681928f027fa5ef7b9ae40f8a7ad",
    "host_features_v3.parquet": "6e5c44e880e76ee9ebf101c85a9e930d2af23614dbe4fcb367902d1b576852ef",
    "audit-eligible-train-host-v1.csv": "88bc70d4fb9a7ee17a8afb7cd8597680f10105b9c0f6caa3579cf940db1770e1",
    "splits.json": "61cc1b5634c3cb9bad04babd3207efeefd567a39e7f2265603f4fd819c4d0e04",
}
META = ["question_id", "episode_id", "date", "attribution_method"]
TAGS = ["ref_target_type", "ref_topic_parent", "ref_topic_leaf", "ref_is_policy"]


def screen(questions, features, membership, train):
    if set(questions) != {*META, *TAGS, "masked_question"} or set(features) != {
        "question_id",
        *TAGS,
        "q_format",
        "q_length",
        "eligible_v3",
        "q_embedding",
    }:
        raise ValueError("Expected only registered v3 fields")
    if (
        not questions.episode_id.isin(train).all()
        or not questions.question_id.is_unique
        or not features.question_id.is_unique
        or questions.isna().any().any()
        or features.isna().any().any()
    ):
        raise ValueError("Invalid TRAIN question scope")
    q = questions.loc[questions.question_id.isin(membership)]
    if set(q.question_id) != set(membership) or set(features.question_id) != set(
        membership
    ):
        raise ValueError("Mismatch with screened IDs")
    linked = q.merge(features, on=["question_id", *TAGS], validate="one_to_one")
    eligible = ~linked.ref_topic_parent.str.startswith(("X", "N"))
    if (
        len(linked) != len(q)
        or not eligible.eq(linked.eligible_v3).all()
        or not linked.q_length.eq(linked.masked_question.str.split().str.len()).all()
    ):
        raise ValueError("Inconsistent reference tags, eligibility or lengths")
    vectors = np.stack(linked.q_embedding)
    if vectors.shape != (len(q), 384) or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
    ):
        raise ValueError("Invalid typed embeddings")
    return (
        linked.loc[eligible]
        .drop(columns=["masked_question", "eligible_v3"])
        .rename(columns={"ref_topic_leaf": "topic", "ref_target_type": "q_target_type"})
        .reset_index(drop=True)
    )


def load_questions(raw, tables):
    import json

    for name, digest in PINS.items():
        path = (raw if name == "host_inputs_v3.parquet" else tables) / name
        if sha(path) != digest:
            raise ValueError(f"Registration mismatch for {name}")
    split = json.loads((tables / "splits.json").read_bytes())
    ids = pd.read_csv(
        tables / "audit-eligible-train-host-v1.csv", usecols=["question_id"]
    ).question_id
    return screen(
        pd.read_parquet(raw / "host_inputs_v3.parquet"),
        pd.read_parquet(tables / "host_features_v3.parquet"),
        ids,
        split["train"],
    )
