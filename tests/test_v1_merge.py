import pytest

from decode_predict.v1_merge import ballot, fleiss, nominal, resolve, validate
from decode_predict.v1_validation import clusters, compare


def test_majority():
    assert resolve([-1, -1, 1]) == {
        "yes_votes": 3,
        "accepted": True,
        "confidence": "strong",
        "sign": -1,
        "status": "resolved",
    }
    assert resolve([1, 1, None])["confidence"] == "weak"
    assert resolve([0, 0, None])["sign"] == 0
    for v in ([0, 1, None], [-1, 0, 1]):
        assert resolve(v)["status"] == "unresolved"
        assert resolve(v)["sign"] is None
    assert resolve([None, None, 1])["status"] == "drop"


def test_ballot():
    vote = {"source_id": "s", "stance_n": 1, "real_stance": "yes", "sign": 0}
    keys = {("s", 1)}
    assert ballot([vote], keys) == {("s", 1): 0}
    for rows in (
        [],
        [vote, vote],
        [{**vote, "sign": True}],
        [{**vote, "real_stance": "no"}],
        [{**vote, "stance_n": 2}],
    ):
        with pytest.raises(ValueError):
            ballot(rows, keys)


def test_rater_metrics():
    assert nominal([[1, 1, None], [-1, -1, -1]]) == 1
    assert nominal([[1, 1, 1]]) is None
    assert nominal([[1, 0], [0, 1]]) == pytest.approx(-0.5)
    assert fleiss([[1, 1, 1], [0, 0, 0]]) == 1
    assert fleiss([[1, 0, 1], [0, 1, 0]]) == pytest.approx(-1 / 3)


def test_evidence_is_literal():
    s = {
        "mode": "own",
        "sign": -1,
        "value": 1,
        "off_target": False,
        "topic_code": "E01",
        "target": "Film",
        "claim": "Bad",
        "evidence_span": "Bad",
    }
    blind = {"k": {"answer_turn": "Bad film"}}
    coded = {"k": {"answer_relation": "reply", "stances": [s]}}
    validate(blind, coded)
    s["evidence_span"] = "Great"
    with pytest.raises(ValueError):
        validate(blind, coded)


def test_validation_keeps_duplicate_predictions_as_extras():
    s = {"evidence_span": "good film", "sign": 1}
    groups = clusters({"v1": [s, s], "a": [s]})
    assert len(groups) == 2 and sum("a" in g for g in groups) == 1
    groups[0].update(reference=1, span=s["evidence_span"])
    result = compare(
        {"k": {"answer_turn": "good film"}}, [("k", g) for g in groups], "v1"
    )
    assert result["matched"]["fraction"] == 1
    assert result["signs"]["1"]["precision"] == 0.5
