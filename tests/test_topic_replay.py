import pandas as pd
import pytest

from decode_predict.topic_replay import assign_topics, codes, paired_change


def test_standalone_and_invalid_parents():
    bank = {"A01": "A01", "E01.2": "E01"}
    item = {"question_id": "q", "topic_code": "A01", "parent_code": ""}
    assert codes([item], bank, ["q"]).parent.item() == "A01"
    with pytest.raises(ValueError, match="parent"):
        codes([{**item, "topic_code": "E01.2"}], bank, ["q"])
    with pytest.raises(ValueError):
        codes([item, item], bank, ["q"])
    with pytest.raises(ValueError):
        codes([item], bank, ["other"])


def test_only_host_codes_change():
    rows = pd.DataFrame(
        {"question_id": ["a", "b", "a"], "sign": [1, 0, -1], "topic": ["old"] * 3}
    )
    final = pd.DataFrame(
        {"parent": ["E01", "X01"], "leaf": ["E01.1", "X01"]}, index=["a", "b"]
    )
    result = assign_topics(rows, final)
    assert result.topic.tolist() == ["E01.1", "missing", "E01.1"]
    assert rows.topic.eq("old").all()
    assert result.sign.equals(rows.sign)
    with pytest.raises(ValueError, match="Missing"):
        assign_topics(rows, final.iloc[:1])


def test_paired_delta_requires_frozen_rows():
    x = pd.DataFrame(
        {
            "source_id": ["a", "b"],
            "question_id": ["q", "r"],
            "sign": [-1, 1],
            "episode_id": ["e", "f"],
            "p_neg": [0.5, 0.5],
        }
    )
    x = x.assign(fold=1, path="P3", tour_id="t", weight=1.0, fit_end="2010-01-01")
    assert paired_change(x, x.iloc[::-1]).change.eq(0).all()
    assert paired_change(x, x.assign(p_neg=[0.8, 0.2])).change.lt(0).all()
    for bad in [x.iloc[:1], x.assign(weight=0.5), x.assign(fold=2), x.assign(sign=0)]:
        with pytest.raises(ValueError):
            paired_change(x, bad)
