import numpy as np
import pandas as pd
import pytest

from decode_predict.path_report import synthetic
from decode_predict.terminal_eval import align, evaluate, forecast, questions


def example():
    coverage = []
    for i in range(2):
        coverage.append(
            {
                "window": ["W_A", "W_B"][i],
                "status": "paired",
                "episode_id": str(i),
                "appearance_id": str(i),
                "date": f"{2025 + i}-06-01",
                "links": [{"turn_id": f"u{i}", "question_id": f"v{i}"}],
            }
        )
    topics = pd.DataFrame(
        {
            "question_id": ["v0", "v1"],
            "parent_code": ["N02", "E04"],
            "topic_code": ["N02", "E04.1"],
        }
    )
    occ = pd.DataFrame(coverage).assign(occasion="press_tour")
    q = questions(coverage, topics, occ)
    assert q.ref_topic_leaf.tolist() == ["missing", "E04.1"]
    pred = forecast(synthetic(), q)
    labels = pred.drop(columns=["M0", "M1"]).iloc[[0, 0, 1]].copy()
    labels = labels.assign(
        stance_id=["x", "y", "z"],
        sign=[1, 0, -1],
        split=labels.window,
        accepted=True,
        off_target=False,
        status="resolved",
        topic_excluded=False,
        model_eligible=True,
        confidence="strong",
    )
    return pred, labels


def test_question_mass_and_paired_intervals():
    pred, labels = example()
    x = align(pred.assign(M1=[0.2, 0.8]), labels)
    assert x.weight.tolist() == [0.5, 0.5, 1.0]
    result = evaluate(x)
    assert result["W_A"]["interval"] is None
    assert result["pooled"]["M1"]["log_loss"] == pytest.approx(-np.log(0.8))
    assert result["pooled"]["M1"]["brier"] == pytest.approx(0.04)
    assert result["pooled"]["M1"]["ece"] == pytest.approx(0.2)
    assert result["decision"] == "M1 better"
    assert evaluate(x.assign(M1=1 / 3))["decision"] == "no demonstrated superiority"
    assert evaluate(x.assign(M1=[0.99, 0.99, 0.01]))["decision"] == "M0 favored"


def test_incomplete_and_duplicate_rows_rejected():
    pred, labels = example()
    for bad in [
        pred.iloc[:1],
        pred.assign(M1=np.nan),
        pred.assign(M0=0.5),
        pred.assign(window="W_A"),
    ]:
        with pytest.raises(ValueError):
            align(bad, labels)
    for bad in [
        labels.assign(sign=None),
        labels.assign(stance_id="x"),
        labels.assign(off_target=True),
    ]:
        with pytest.raises(ValueError):
            align(pred, bad)
    missing = labels.assign(
        accepted=False, model_eligible=False, status="drop", sign=None
    )
    assert evaluate(align(pred, missing))["pooled"]["questions"] == 0


def test_no_approval_no_file_access(tmp_path):
    from runpy import run_path

    runner = run_path("scripts/registered-comparison.py")
    with pytest.raises(ValueError, match="Require owner"):
        runner["run_once"](None, tmp_path, tmp_path, tmp_path, "f" * 64, 999999)


def test_paired_bootstrap_keeps_multiple_questions_from_same_appearance():
    pred, labels = example()
    rows = align(pred.assign(M1=[0.25, 0.6]), labels)
    extra = rows.iloc[[2]].assign(
        question_id="another", source_id="another", stance_id="extra", M1=0.8
    )
    report = evaluate(pd.concat([rows, extra], ignore_index=True))
    assert report["W_B"]["interval"] is None
    # With two clusters the extreme bootstrap draws repeat one entire appearance.
    da = np.log((2 / 3) / 0.75)
    db = (np.log((1 / 3) / 0.6) + np.log((1 / 3) / 0.8)) / 2
    assert report["pooled"]["interval"] == pytest.approx(sorted([da, db]))
    assert report["pooled"]["delta"] == pytest.approx((da + 2 * db) / 3)
