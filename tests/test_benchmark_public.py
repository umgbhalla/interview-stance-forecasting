import io
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from decode_predict.repeat_agreement import agreement, pairs

bench = run_path("reports/benchmark/score.py")


@pytest.mark.parametrize(
    "body", ["a,0.5\na,0.4", "a,nan", "a,-.1", "a,1.1", "a,inf", "a,0,x"]
)
def test_submission_errors(body):
    with pytest.raises(ValueError):
        bench["submission"](io.StringIO("question_id,p_neg\n" + body))


def test_question_weight_and_probability_edges():
    data = [
        (w, {"question_id": q, "sign": s, "appearance_id": w})
        for w, q, s in [("1", "a", -1), ("1", "a", 1), ("2", "b", 0)]
    ]
    p = bench["submission"](io.StringIO("question_id,p_neg\na,.5\nb,1\n"))
    r = bench["score"](data, p)
    assert r["pooled"]["log_loss"] == pytest.approx((-np.log(0.5) - np.log(1e-15)) / 2)
    assert r["pooled"]["brier"] == pytest.approx(0.625)
    assert r["pooled"]["ece"] == pytest.approx(0.5)
    assert r["1"]["brier"] == 0.25
    for wrong in [{"a": 0.2}, {**p, "z": 0.2}]:
        with pytest.raises(ValueError):
            bench["score"](data, wrong)


def test_reference_scores():
    saved = json.loads(Path("reports/benchmark/reference.json").read_text())
    official = json.loads(Path("reports/terminal/result.json").read_text())["scores"]
    for key, name in [("P3", "M1"), ("P0.uniform", "M0")]:
        for window, stat in saved["sealed_2026"][key].items():
            for metric, value in official[window][name].items():
                assert stat[metric] == value
        assert saved["train_folds"][key]["pooled"]["questions"] == 149


def test_cross_year_repeats():
    q = pd.DataFrame(
        {
            "date": [
                "2010-01-01",
                "2010-03-02",
                "2011-01-01",
                "2012-03-03",
                "2012-01-01",
            ],
            "appearance_id": ["a", "b", "b", "c", "d"],
            "invites": ["neutral"] * 3 + ["positive", "neutral"],
            "ref_topic_leaf": ["A"] * 4 + ["B"],
            "neg": [0.5, 0, 1, 0, 0],
            "zero": [0] * 5,
            "pos": [0.5, 1, 0, 1, 1],
        }
    )
    i, j = pairs(q)
    assert list(zip(i, j, strict=True)) == [(0, 2)]
    stats = agreement(q, i, j, np.ones((3, len(q))))
    assert stats["agreement"] == 0.5 and stats["interval"] == [0.5, 0.5]
