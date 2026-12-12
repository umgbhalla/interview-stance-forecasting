import pytest

from decode_predict.host_topic_agreement import agreement, compare, index, reconcile

BANK = {"P": "P", "a": "P", "b": "P", "Q": "Q"}


def row(q, code, source="agree"):
    return {
        "question_id": q,
        "topic_code": code,
        "parent_code": BANK[code],
        "source": source,
    }


def test_pair_by_id():
    scores = compare(
        {"1": "a", "2": "Q", "3": "b", "4": "Q"},
        {"4": "Q", "3": "a", "2": "Q", "1": "a"},
        BANK,
    )
    assert scores["parent"]["kappa"] == 1
    assert scores["leaf"]["same"] == 3
    assert scores["leaf"]["kappa"] == pytest.approx(0.6)
    assert agreement([("a", "a")])["kappa"] is None
    with pytest.raises(ValueError):
        compare({"1": "a"}, {"2": "a"}, BANK)


def test_root_parent_and_validation():
    r = row("1", "P") | {"parent_code": ""}
    assert index([r], ["1"], BANK) == {"1": "P"}
    for rows in (
        [r, r],
        [],
        [r | {"topic_code": "a"}],
        [r | {"topic_code": "invalid"}],
    ):
        with pytest.raises(ValueError):
            index(rows, ["1"], BANK)
    with pytest.raises(ValueError):
        index([r], ["1"], BANK, coder=True)


def test_resolve_exact_disputes_only():
    a, b = {"1": "a", "2": "Q"}, {"2": "Q", "1": "b"}
    final = [row("2", "Q"), row("1", "P", "resolved")]
    resolved = [row("1", "P")]
    assert reconcile(a, b, resolved, final, BANK) == {"1": "P", "2": "Q"}
    for wrong in ([], resolved + [row("2", "Q")], [row("1", "b")]):
        with pytest.raises(ValueError):
            reconcile(a, b, wrong, final, BANK)
    with pytest.raises(ValueError):
        reconcile(a, b, resolved, [final[0], row("1", "P")], BANK)
