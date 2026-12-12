from collections import defaultdict

import pandas as pd
import pytest

from decode_predict.gold_recall import match, summarize


def audit(targets, *, start=4, end=9, quote="bravo"):
    passages = pd.DataFrame(
        {
            "source_id": ["a:1:0"],
            "episode_id": ["a"],
            "question_id": ["q"],
            "answer_turn": ["bad bravo"],
        }
    )
    gold = pd.DataFrame(
        {
            "source_id": ["a:1:0"] * 3,
            "episode_id": ["a"] * 3,
            "question_id": ["q"] * 3,
            "evidence_span": ["bad", "bravo", "other"],
            "stance_n": [1, 2, 3],
            "sign": [-1, 1, 0],
            "ref_topic_parent": ["P"] * 3,
            "ref_topic_leaf": ["P1"] * 3,
            "on_question_target": ["yes", "yes", "no"],
        }
    )
    machine = pd.DataFrame(
        {
            "source_id": ["a:1:3", "a:2:0"],
            "episode_id": ["a"] * 2,
            "question_id": ["q"] * 2,
            "span_start": [start, 0],
            "span_end": [end, 3],
            "quote": [quote, "bad"],
            "sign": [-1, -1],
            "answer_topic_parent": ["P"] * 2,
            "answer_topic_leaf": ["P2"] * 2,
        }
    )
    return match(
        passages, gold, machine, targets, defaultdict(list, {"a:1:0": ["bad bravo"]})
    )


def test_wrong_sign_is_paired_and_missing_is_not_neutral():
    rows, fp = audit({"a:1:3": 2})
    assert fp == [] and rows.scope.tolist() == [
        "single_chunk",
        "single_chunk",
        "outside_turn",
    ]
    result = summarize(rows)
    assert result["matrix"] == {
        "-1": [0, 0, 0, 1],
        "0": [0, 0, 0, 1],
        "1": [1, 0, 0, 0],
    }
    assert result["sign_correct"] == 0 and result["matches"] == 1
    assert result["parent_correct"] == 1 and result["leaf_correct"] == 0


def test_rejected_target_counts_fp_and_miss():
    rows, fp = audit({"a:1:3": None})
    assert fp == ["a:1:3"] and summarize(rows)["matches"] == 0


def test_link_requires_review_span_and_source_integrity():
    with pytest.raises(ValueError, match="Unreviewed"):
        audit({})
    with pytest.raises(ValueError, match="overlapping"):
        audit({"a:1:3": 1})
    with pytest.raises(ValueError, match="passage mismatch"):
        audit({"a:1:3": 2}, quote="edited")
