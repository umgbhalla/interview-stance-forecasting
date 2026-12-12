import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decode_predict.secondary import holm, summarize


def test_holm_and_paired_questions():
    assert holm({"a": 0.012, "b": 0.015}) == {"a": 0.024, "b": 0.024}
    assert holm({"a": 0.8, "b": 0.9}) == {"a": 1.0, "b": 1.0}
    x = pd.DataFrame(
        {
            "weight": [0.5, 0.5, 1.0],
            "appearance_id": ["a", "a", "b"],
            "question_id": ["x", "x", "y"],
            "sign": [1, 0, -1],
            "secondary": [0.25, 0.25, 0.75],
            "M1": [0.2, 0.2, 0.8],
        }
    ).assign(M0=1 / 3)
    result = summarize(x)
    assert result["log_loss"] == pytest.approx(-np.log(0.75))
    assert result["brier"] == pytest.approx(0.0625)
    assert result["ece"] == pytest.approx(0.25)
    assert result["secondary-M0"]["interval"][1] < 0
    assert result["secondary-M1"]["interval"][0] > 0
    assert result["secondary-M0"]["p"] == pytest.approx(2 / 1001)


def test_history_and_model_state():
    root = Path("reports/secondary/p7")
    fit = root / "history/m2-fit.json"

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert (
        sha(fit) == "4dabb10d8da446079da445dbdfce9aa0e17fc597fbc59fa3e53b1f1d10854e8f"
    )
    assert (
        sha(root / "history/P7-addendum.md")
        == "365a67e27098aef1fe48863f0f97806b54791f4340c8f97acf19e95eaf439796"
    )
    receipt = json.loads(fit.read_text())
    assert sha(Path("src/decode_predict/p7.py")) == receipt["code"]
    assert sha(Path("configs/paths/p7.json")) == receipt["grid"]
    for seed, expected in zip(receipt["seeds"], receipt["models"], strict=True):
        text = (root / "models" / f"{seed}.txt").read_text()
        assert hashlib.sha256(json.dumps(text).encode()).hexdigest() == expected
