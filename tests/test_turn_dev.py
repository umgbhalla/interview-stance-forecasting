import pytest

from decode_predict.gold_dev import partition
from decode_predict.transform.turn import prepare
from decode_predict.turn_score import score


def test_split():
    ids = set(map(str, range(100)))
    split = partition(ids, {"1", "2"})
    assert split.count(",dev") == split.count(",test") == 50
    assert sum(line in ("1,dev", "2,dev") for line in split.splitlines()) == 1
    assert partition(ids, {"2", "1"}) == split


def test_mask():
    prompt, restore = prepare(
        {
            "name": "Test Person",
            "aliases": ["Test"],
            "mask_names": "Jane",
            "context_mask_names": "",
        },
        {"host_question": "Test Person?", "answer_turn": "Jane!"},
    )
    assert "Jane" not in prompt and "Test Person" not in prompt
    assert restore == {"SPEAKER": "Test Person", "PERSON_0": "Jane"}


def test_scoring():
    rows = {"a": {"answer_turn": "Good idea. Bad execution."}}
    gold = [
        {"source_id": "a", "sign": s, "evidence_span": q}
        for s, q in [(1, "Good idea."), (-1, "Other context")]
    ]
    p = {
        "value": -1,
        "sign": -1,
        "topic_code": "E01",
        "mode": "own",
        "evidence_span": "good idea",
    }
    data = {"a": {"stances": [p, dict(p, evidence_span="Bad execution")]}}
    result = score(rows, gold, data, {0: 0})
    assert result["in_turn"]["matrix"] == [[0] * 4, [0] * 4, [1, 0, 0, 0], [1, 0, 0, 0]]
    assert result["full"]["matrix"][0] == [0, 0, 0, 1]
    assert score(rows, gold, data, {1: 0})["disjoint"] == [1]
    with pytest.raises(ValueError):
        score(rows, gold, data, {0: 0, 1: 0})
    with pytest.raises(ValueError):
        score(rows, gold, {}, {})
    p["evidence_span"] = "invented"
    with pytest.raises(ValueError):
        score(rows, gold, data, {})
