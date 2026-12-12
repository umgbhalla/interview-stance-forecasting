import pytest

from decode_predict.dev_agreement import accuracy, agreement, paired


def test_multiple_claims_one_turn_and_disjoint_evidence():
    rows = [
        {"source_id": "q", "topic_code": "A01.1", "parent": "A01", "sign": sign}
        for sign in (-1, 1, 0)
    ]
    left = paired(rows, {0: 4, 1: 3, 2: 7}, [2])
    right = paired(rows[::-1], {1: 3, 2: 4}, [])
    assert len(left) == 2
    n, scores = agreement(left, right)
    assert n == 2 and scores["sign"] == 1 and scores["0"] is None
    assert scores["topic_code"] is None
    right[4] = {**right[4], "source_id": "other"}
    with pytest.raises(ValueError, match="Cross-passage"):
        agreement(left, right)
    with pytest.raises(ValueError, match="one-to-one"):
        paired(rows, {0: 3, 1: 3}, [])


def test_recovery_counts_misses_and_separates_extras():
    assert accuracy([[2, 1, 0, 3], [1, 0, 0, 1], [0, 0, 2, 0], [1, 3, 1, 0]]) == (
        4,
        10,
        5,
    )
    assert agreement({}, {})[0] == 0
