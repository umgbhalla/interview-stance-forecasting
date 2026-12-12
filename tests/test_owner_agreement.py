import pytest

from decode_predict.owner_agreement import compare


def fixture():
    mapping = [
        {
            "item_id": str(i),
            "opus_decision": "outside_turn"
            if i >= 21
            else "drop"
            if i >= 18
            else "keep",
            "opus_sign": "0",
        }
        for i in range(24)
    ]
    owner = [
        {
            "item_id": str(i),
            "owner_real_stance": "yes" if i < 18 else "no",
            "owner_sign": "0" if i < 18 else "",
        }
        for i in range(24)
    ]
    return mapping, owner


def test_owner_votes():
    mapping, owner = fixture()
    for i in range(6):
        summary, _ = compare(mapping, owner[::-1])
        assert summary["keep_drop"] == [21, 21]
        assert summary["sign_on_mutual_keeps"] == [18 - i, 18]
        assert summary["joint"] == [21 - i, 21]
        assert summary["overrides"] == 24
        owner[i]["owner_sign"] = "-1"


def test_missing_duplicate_and_blank_votes():
    mapping, owner = fixture()
    for rows in (owner[:-1], owner[:-1] + owner[:1]):
        with pytest.raises(ValueError):
            compare(mapping, rows)
    owner[0]["owner_sign"] = ""
    with pytest.raises(ValueError):
        compare(mapping, owner)


def test_partial_overrides():
    mapping, owner = fixture()
    owner[1].update(owner_real_stance="", owner_sign="")
    owner[2]["owner_sign"] = "-1"
    summary, overrides = compare(mapping, owner)
    assert "1" not in overrides and overrides["2"] == -1
    assert summary["joint"] == [19, 20]
