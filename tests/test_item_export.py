from dataclasses import replace

import pandas as pd
import pytest

from decode_predict.item_export import item_table
from decode_predict.item_links import Candidate


def fixture():
    proposals = []
    verified = {}
    for i in range(80):
        key = f"q{i}"
        group = []
        for rank in range(1, 6):
            cosine = 1.0 - rank / 10
            item = f"i{rank}"
            proposals.append((key, item, rank, "unverified", cosine))
            group.append(
                Candidate(
                    item, cosine, "SAME_ITEM" if rank == 1 else "NONE", -1, "same_item"
                )
            )
        verified[key] = group
    frame = pd.DataFrame(
        proposals, columns=["question_id", "item_id", "rank", "status", "cosine"]
    )
    return frame, verified, {f"q{i}": ("i1", -1) for i in range(60)}


def test_unverified_no_item_or_polarity(tmp_path):
    frame, verified, _ = fixture()
    result = item_table(verified, frame)
    assert len(result) == 80 and result.question_id.is_unique
    assert result.match_type.eq("UNRESOLVED").all()
    assert (
        result[["item_id", "anchor_match", "polarity", "audit_probability"]]
        .isna()
        .all()
        .all()
    )
    assert not result.audit_selected.any()
    result.to_parquet(tmp_path / "items.parquet")
    pd.testing.assert_frame_equal(result, pd.read_parquet(tmp_path / "items.parquet"))
    with pytest.raises(ValueError, match="ranked"):
        item_table(verified, frame.iloc[:-1])
    with pytest.raises(ValueError, match="Invalid TRAIN"):
        item_table(verified, frame.assign(answer="not allowed"))


def test_accepted_links_require_grades_and_have_seeded_audit():
    frame, verified, gold = fixture()
    with pytest.raises(ValueError, match="grades"):
        item_table(verified, frame, verified=verified)

    def build():
        return item_table(verified, frame, verified=verified, gold=gold)

    result = build()
    assert result.polarity.eq(-1).all() and result.item_id.eq("i1").all()
    assert result.audit_selected.sum() == 8 and result.audit_probability.eq(0.1).all()
    pd.testing.assert_frame_equal(result, build())
    for i in range(60, 77):
        key = f"q{i}"
        verified[key][0] = replace(verified[key][0], match="DISAGREE")
    with pytest.raises(ValueError, match="20%"):
        build()
    verified["q76"][0] = replace(verified["q76"][0], match="NONE")
    result = build()
    assert result.decision.eq("review").sum() == 16
    assert result.loc[result.decision.ne("accept"), "item_id"].isna().all()
    verified["q0"][0] = replace(verified["q0"][0], cosine=float("nan"))
    with pytest.raises(ValueError, match="mismatch"):
        build()
