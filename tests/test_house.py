import numpy as np
import pandas as pd
import pytest

from decode_predict.house import HouseModel


def sample():
    return pd.DataFrame(
        [
            {
                "split": "train",
                "source_id": f"s{i}",
                "question_id": f"q{i}",
                "episode_id": f"e{i}",
                "tour_id": f"t{i // 2}",
                "medium": "news" if i % 2 else "print",
                "date": f"{2001 + i // 4}-01-0{1 + i % 4}",
                "q_length": 10,
                "ref_is_policy": False,
                "ref_topic_parent": "E01",
                "topic": "E01.1",
                "sign": -1 if i % 2 else 1,
            }
            for i in range(32)
        ]
    )


def test_centered_effects_and_forecast():
    x = sample()
    m = HouseModel().fit(x)
    assert np.isclose(m.effects.log_odds.sum(), 0)
    news = m.effects.set_index("medium").loc["news"]
    assert news.low > 0 and news.low < news.log_odds < news.high
    assert not m.effects.pooled.any()
    q = x.iloc[:3].assign(
        date="2015-10-01",
        question_id=["q", "r", "s"],
        episode_id=["one", "two", "three"],
        tour_id="new",
        medium=["news", "print", "unknown"],
    )
    p = m.predict_neg(q.drop(columns="sign"))
    assert 0 < p[1] < p[2] < p[0] < 1
    np.testing.assert_array_equal(p, m.predict_neg(q.assign(sign=1)))
    with pytest.raises(ValueError, match="strictly later"):
        m.predict_neg(x)
    with pytest.raises(ValueError, match="TRAIN"):
        m.predict_neg(q.assign(split="held_out"))
    with pytest.raises(ValueError, match="TRAIN"):
        m.fit(x.assign(split="held_out"))


def test_weak_contrasts_pool_and_duplicate_labels_share_weight():
    x = sample().assign(sign=np.tile([1, 1, -1, -1], 8))
    m = HouseModel().fit(x)
    assert m.effects.pooled.all()
    duplicate = x.assign(source_id="second" + x.source_id)
    b = HouseModel().fit(pd.concat([x, duplicate], ignore_index=True))
    pd.testing.assert_frame_equal(m.effects, b.effects)
    with pytest.raises(ValueError, match="two media"):
        m.fit(x.assign(medium="one"))


def test_nested_forecasts_ignore_last_window_outcomes():
    from decode_predict.house import nested_house_cv

    x = sample()
    x = x.assign(weight=1.0, q_format="unknown", stance=x.sign)
    a, effects, summary = nested_house_cv(x)
    assert effects.groupby("fold").size().eq(2).all()
    assert np.isfinite(summary["low"])
    assert summary["tours"] == a.tour_id.nunique()
    x.loc[x.episode_id.isin(a[a.fold == 3].episode_id), ["sign", "stance"]] = 0
    b = nested_house_cv(x)[0]
    pd.testing.assert_frame_equal(a.drop(columns="sign"), b.drop(columns="sign"))
    assert set(a.choice) <= {"house", "drift"}
