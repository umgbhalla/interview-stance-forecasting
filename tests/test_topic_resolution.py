import pandas as pd
import pytest

from decode_predict.topic_resolution import compare, read_codes


def test_pairing_ignores_order_but_rejects_changed_history():
    a = pd.DataFrame(
        {
            "source_id": ["s1", "s2"],
            "episode_id": ["e1", "e2"],
            "sign": [1, -1],
            "p_neg": [0.25, 0.75],
            "question_id": ["a", "b"],
        }
    ).assign(weight=1.0, path="P3", fold=1, tour_id="tour", fit_end="2009-01-01")
    assert compare(a, a.iloc[::-1]).leaf_minus_parent.eq(0).all()
    assert compare(a, a.assign(p_neg=0.5)).high.lt(0).all()
    for other in (
        a.iloc[:1],
        a.assign(fit_end="2011-01-01"),
        a.assign(weight=0.1),
        a.assign(sign=0),
    ):
        with pytest.raises(ValueError):
            compare(a, other)


def test_topic_release_is_frozen(tmp_path):
    path = tmp_path / "final.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="Unregistered"):
        read_codes(path)
