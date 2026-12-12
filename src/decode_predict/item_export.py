"""Offline C6 TRAIN export. Never use retrieval rank as a verified link."""

import json
import math
from pathlib import Path

import pandas as pd

from .host_eval import sha
from .item_links import MATCHES, audit, calibrate, decide, read_csv
from .typed_train import PINS, load_questions


def item_table(questions, proposals, *, verified=None, gold=None, seed=4845):
    """One row per eligible ID. Verification requires the complete candidate set."""
    ids = list(questions)
    required = {"question_id", "item_id", "rank", "status", "cosine"}
    if (
        not ids
        or len(set(ids)) != len(ids)
        or set(proposals) != required
        or set(proposals.question_id) != set(ids)
        or proposals.isna().any().any()
        or not proposals.status.eq("unverified").all()
        or not proposals.cosine.between(-1.000001, 1.000001).all()
        or proposals.duplicated(["question_id", "item_id"]).any()
    ):
        raise ValueError("Invalid TRAIN proposals")
    groups = {key: g.sort_values("rank") for key, g in proposals.groupby("question_id")}
    if any(
        g["rank"].tolist() != [1, 2, 3, 4, 5] or not g.cosine.is_monotonic_decreasing
        for g in groups.values()
    ):
        raise ValueError("Expected ranked top five per question")
    if (verified is None) != (gold is None):
        raise ValueError("Both verification and grades are required")
    accepted = {}
    state = dict.fromkeys(ids, "unverified")
    if verified is not None:
        if set(verified) != set(ids) or not gold.keys() <= verified.keys():
            raise ValueError("Incomplete verification")
        for key, group in groups.items():
            if len(verified[key]) != 5:
                raise ValueError("Incomplete candidate decisions")
            for row, c in zip(group.itertuples(), verified[key], strict=True):
                if (
                    row.item_id != c.item_id
                    or not math.isfinite(c.cosine)
                    or abs(row.cosine - c.cosine) > 1e-6
                    or c.match not in [*MATCHES, "INVALID", "DISAGREE"]
                ):
                    raise ValueError("Candidate mismatch")
        lo, hi = calibrate({key: verified[key] for key in gold}, gold)
        for key, group in verified.items():
            state[key], choice = decide(group, lo, hi)
            if choice is not None:
                accepted[key] = choice
        if list(state.values()).count("review") > 0.2 * len(ids):
            raise ValueError("Review band exceeds 20% of TRAIN questions")
    sample = audit(accepted, seed)
    rows = []
    for key in ids:
        link = accepted.get(key)
        rows.append(
            {
                "question_id": key,
                "item_id": link.item_id if link else None,
                "polarity": link.polarity if link else None,
                "match_type": "SAME_ITEM" if link else "UNRESOLVED",
                "anchor_match": link.anchor_match if link else None,
                "decision": state[key],
                "audit_selected": key in sample,
                "audit_probability": len(sample) / len(accepted) if link else None,
            }
        )
    return pd.DataFrame(rows).astype(
        {
            "item_id": "string",
            "polarity": "Int8",
            "anchor_match": "string",
            "audit_probability": "Float64",
        }
    )


def export():
    """Materialize only the existing unverified reference retrieval snapshot."""
    tables = Path("data/derived/ben-affleck")
    path = Path("runs/typed-questions/candidates.csv")
    questions = load_questions(Path("data/raw/ben-affleck"), tables)
    candidates = pd.read_csv(path)
    bank = read_csv("configs/item_anchors.csv")
    if not candidates.item_id.isin(
        [r["item_id"] for r in bank if r["split_origin"] == "train"]
    ).all():
        raise ValueError("Unknown TRAIN anchor")
    result = item_table(questions.question_id, candidates)
    out = tables / "items.parquet"
    if out.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(out), result)
    else:
        result.to_parquet(out, index=False)
    receipt = {
        "inputs": PINS,
        "candidates": sha(path),
        "bank": sha(Path("configs/item_anchors.csv")),
        "items": sha(out),
        "questions": len(result),
        "verified": int(result.item_id.notna().sum()),
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    export()
