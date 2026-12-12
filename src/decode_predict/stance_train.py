"""Map the #5200 v1 stance contract onto the question-level TRAIN harness."""

import pandas as pd

from .ingest_registry import CUTOFF
from .paths import QUERY, check

KEYS = ["episode_id", "question_id", "date", "attribution_method"]


def join_v1(labels, questions):
    """Join one screened TRAIN track. Require host coverage for every kept stance."""
    fields = [
        "stance_id",
        "source_id",
        "stance_n",
        *KEYS,
        "accepted",
        "off_target",
        "sign",
        "confidence",
    ]
    x = labels[fields].copy()
    if "split" in labels and not labels.split.eq("train").fillna(False).all():
        raise ValueError("TRAIN labels only")
    if not questions.split.eq("train").fillna(False).all() or any(
        frame.date.ge(CUTOFF.isoformat()).any() for frame in (x, questions)
    ):
        raise ValueError("Require pre-cutoff TRAIN data")
    if (
        x[["source_id", "stance_id", "stance_n", *KEYS]].isna().any().any()
        or not x.stance_id.is_unique
        or not pd.api.types.is_integer_dtype(x.stance_n)
        or x.stance_n.lt(1).any()
        or not x.stance_id.eq(x.source_id + ":s:" + x.stance_n.astype(str)).all()
        or x.groupby("source_id")[KEYS].nunique().gt(1).any().any()
    ):
        raise ValueError("Inconsistent v1 stance identity")
    if not all(pd.api.types.is_bool_dtype(x[k]) for k in ["accepted", "off_target"]):
        raise ValueError("Expected boolean verification flags")
    keep = x.accepted.fillna(False) & ~x.off_target.fillna(True) & x.sign.notna()
    # The release adds a modelling screen to the original #5200 contract.
    for name, required in (("model_eligible", True), ("topic_excluded", False)):
        if name in labels:
            if not pd.api.types.is_bool_dtype(labels[name]):
                raise ValueError("Expected boolean eligibility flags")
            keep &= labels[name].eq(required).fillna(False)
    if "status" in labels:
        keep &= labels.status.eq("resolved").fillna(False)
    kept = x.loc[keep, ["stance_id", "source_id", *KEYS, "sign", "confidence"]].rename(
        columns={"source_id": "turn_id", "stance_id": "source_id"}
    )
    if (
        kept.empty
        or not kept.confidence.isin(["strong", "weak"]).all()
        or not kept.sign.isin([-1, 0, 1]).all()
    ):
        raise ValueError("Need accepted, resolved on-target v1 labels")
    kept["sign"] = kept.sign.astype(int)
    columns = ["split", "attribution_method", *QUERY]
    if "appearance_id" in questions:
        columns.append("appearance_id")
    rows = kept.merge(
        questions[columns], on=KEYS, how="left", validate="many_to_one", indicator=True
    )
    if not rows.pop("_merge").eq("both").all():
        raise ValueError("Missing host features for retained stance")
    rows["weight"] = 1 / rows.groupby("question_id").source_id.transform("size")
    rows = rows.sort_values(["date", "question_id", "source_id"]).reset_index(drop=True)
    check(rows)
    return rows
