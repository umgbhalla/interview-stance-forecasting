import numpy as np
import pandas as pd
import pytest

from decode_predict.host_ladder import _history
from decode_predict.rule_paths import RULES, rule_forecast


def test_history_excludes_same_day_episode_and_future():
    bank = pd.DataFrame(
        {
            "date": [
                "2020-01-01",
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
                "2020-01-04",
            ],
            "episode_id": list("abxyz"),
            "topic": "film",
            "neg": [0, 1, 1, 1, 1],
            "zero": [1, 0, 0, 0, 0],
        }
    )
    q = pd.DataFrame(
        {
            "date": ["2020-01-03"] * 2,
            "episode_id": "x",
            "topic": ["film", "new"],
            "q_length": 3,
            "q_controversy": False,
        }
    )
    result = _history(bank, q)
    assert result.last_neg.tolist() == [0.5, 0.5]
    assert result.topic_count.tolist() == [2, 0]
    assert result.days_since_topic.tolist() == [2, 0]
    pd.testing.assert_frame_equal(result, _history(bank.iloc[:2], q))


@pytest.mark.parametrize("name", RULES)
def test_binary_votes_have_replayable_paths_and_finite_probabilities(name):
    rng = np.random.default_rng(10)
    train = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = np.eye(3)[np.where(train.a > 0, 0, 2)]
    test = train.iloc[:8].reset_index(drop=True)
    p, paths = rule_forecast(name, train, test, y)
    assert (p > 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    for pred, path in zip(p, paths, strict=True):
        assert "negative vote" in path
        assert float(path.split("P(neg) ")[1]) == pred[0]
        assert "constant prefix" not in path
    constant, paths = rule_forecast(
        name, train, test, np.tile([0, 0, 1], (len(train), 1))
    )
    assert all("constant prefix" in s for s in paths)
    assert (constant[:, 2] > 0.95).all()
