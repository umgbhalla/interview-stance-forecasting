from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decode_predict.dynamic import DynamicTwin

FIXTURE = Path(__file__).resolve().parents[1] / "data/fixtures/dynamic"
TOPICS = pd.read_csv(FIXTURE / "topic_axes.csv")
T3 = pd.read_csv(FIXTURE / "t3.csv")


def test_walk(tmp_path):
    model = DynamicTwin(TOPICS)
    assert model.fit(T3.iloc[::-1]) is None
    assert model.divergences == 0
    assert model.draws.shape == (600, 7, 2)
    # Independent exact Gaussian conditioning on each axis checks the full path.
    years = (model.days - model.days[0]) / 365.25
    prior = 1 + 0.5**2 * np.minimum.outer(years, years)
    gain = np.linalg.solve(prior + 0.75**2 * np.eye(len(years)), prior)
    exact = gain @ T3.pivot(index="date", columns="axis", values="position").to_numpy()
    np.testing.assert_allclose(model.draws.mean(axis=0), exact, atol=0.12)
    np.testing.assert_allclose(
        model.draws.var(axis=0),
        np.diag(prior - gain @ prior)[:, None].repeat(2, axis=1),
        atol=0.07,
    )
    questions = pd.DataFrame(
        {"topic": ["studio_control", "unknown", "taxation"], "gold_stance": [2, 1, -2]}
    )
    assert model.predict(questions) == [-1, None, 1]
    path = tmp_path / "trajectory.png"
    model.plot(path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_one_date_one_axis():
    model = DynamicTwin(TOPICS)
    model.fit(T3.iloc[:1])
    assert model.predict(TOPICS) == [-1, None]


def test_bad_rows():
    for column, value in [
        ("split", "test"),
        ("axis", 0),
        ("position", 2.1),
        ("position", np.nan),
    ]:
        with pytest.raises(ValueError):
            DynamicTwin(TOPICS).fit(T3.assign(**{column: value}))
    with pytest.raises(ValueError):
        DynamicTwin(pd.concat([TOPICS, TOPICS]))


def test_stance_calibration_and_missing_signal(monkeypatch):
    model = DynamicTwin(pd.DataFrame({"topic": ["x", "y"], "axis": [1, 1]}))
    t1 = pd.DataFrame(
        {
            "source_id": list("abcde"),
            "topic": list("xxyyz"),
            "stance": [1, -1, -1, 1, 2],
        }
    )
    t3 = pd.DataFrame(
        {
            "source_id": list("aabbccddee"),
            "axis": [1, 2] * 5,
            "position": [-1, 0, 1, 0, -1, 0, 1, 0, 0, 0],
        }
    )

    def walk(records):
        assert records.position.tolist() == [-1, 1, -1, 1]
        model.draws = np.array([[[-1.0, 0.0]]])

    monkeypatch.setattr(model, "_fit_walk", walk)
    model.fit(t3, stances=t1)
    q = pd.DataFrame({"topic": ["x", "y", "z", "unknown"]})
    assert model.predict(q) == [1, -1, 2, None]
    with pytest.raises(ValueError):
        model.fit(t3, stances=t1.assign(split="test"))
    with pytest.raises(ValueError):
        model.fit(t3.iloc[:-1], stances=t1)
