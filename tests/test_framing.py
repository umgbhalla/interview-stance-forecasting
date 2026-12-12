import json

import numpy as np
import pandas as pd
import pytest

from decode_predict import framing
from decode_predict.dynamic_paths import _kernel


def sample():
    return pd.DataFrame(
        {
            "question_id": range(30),
            "occasion": "press_tour",
            "ref_topic_parent": "E02",
            "ref_topic_leaf": "E02.5",
            "invites": ["negative", "neutral", "positive"] * 10,
            "tone": "neutral",
            "qtype": "opinion",
            "sign": [-1, 0, 1] * 10,
            "weight": 1.0,
            "split": "train",
        }
    )


def test_only_three_categorical_offsets():
    x = framing.design(sample())
    k, d = _kernel(x, x, walk=False)
    new, v = framing.covariance(x, x)
    np.testing.assert_allclose(v - d, 0.75)
    np.testing.assert_allclose(
        new - k, 0.5 + 0.25 * np.equal.outer(x.invites.to_numpy(), x.invites.to_numpy())
    )
    with pytest.raises(ValueError):
        framing.FramedP3(sample().assign(split="test"))


def test_contrast_and_invariance():
    x = sample()
    model = framing.FramedP3(x)
    p = model.predict(x)
    np.testing.assert_allclose(
        p, model.predict(x.assign(answer="changed", sign=-1, source="x"))
    )
    delta, odds, diff = model.effects(x)["positive"]
    assert delta > 0 and odds == pytest.approx(np.exp(delta))
    assert diff == pytest.approx(p[0] - p[2])
    twice = pd.concat([x, x], ignore_index=True).assign(weight=0.5)
    np.testing.assert_allclose(p, framing.FramedP3(twice).predict(x))


def test_reject_altered_release(tmp_path):
    for i in range(1, 8):
        d = tmp_path / f"batch-{i:03}"
        d.mkdir()
        (d / "final.json").write_text(
            json.dumps([{"question_id": i, "answer": "unexpected"}])
        )
    with pytest.raises(ValueError, match="release"):
        framing.attach(sample(), tmp_path, tmp_path / "unused")
