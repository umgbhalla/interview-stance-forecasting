from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decode_predict.path_report import (
    ceiling,
    configs,
    load_dev,
    metrics,
    report,
    synthetic,
)
from decode_predict.paths import FIT, FLOORS, QUERY, _blend, check, nested, predict

ROOT = Path("runs/paths")
SPECS = configs(ROOT)


def test_nested_same_rows_no_future_labels():
    def plugin(fit, q):
        assert list(fit) == FIT and list(q) == QUERY
        assert q.question_id.is_unique and fit.date.max() < q.date.min()
        assert set(fit.episode_id).isdisjoint(q.episode_id)
        return np.full(len(q), 0.3)

    rows = synthetic().assign(answer_target="forbidden")
    paths = {"P3": plugin, "P4": plugin}
    oof, decisions = nested(rows, SPECS, paths)
    assert len(decisions) == 3
    assert oof.path.nunique() == 9
    assert oof.groupby(["fold", "source_id"]).path.nunique().eq(9).all()
    assert oof.groupby(["question_id", "path"]).p_neg.nunique().eq(1).all()
    assert oof.groupby(["path", "question_id"]).weight.sum().eq(1).all()
    assert oof.p_neg.between(0, 1).all()
    assert len(ceiling(rows, oof)) == 10
    rows.loc[rows.date > decisions[-1]["fit_end"], "sign"] *= -1
    other, events = nested(rows, SPECS, paths)
    assert decisions == events
    pd.testing.assert_series_equal(oof.p_neg, other.p_neg)


def test_question_vote_and_plugin_guards():
    x = synthetic()
    fit = x.iloc[:2]
    q = x.iloc[[4]]
    p = predict(fit, q, SPECS, {})
    assert p["P1.3"][0] == pytest.approx((0.5 + 0.5) / 2.5)
    assert p["P0.prior"][0] == p["P1.3"][0]
    with pytest.raises(ValueError, match="earlier"):
        predict(fit, fit.iloc[:1], SPECS, {})
    with pytest.raises(ValueError, match="30 verified"):
        predict(fit.assign(shared_item=True), q, SPECS, {"P5": None})
    for invalid in ([np.nan], [1.1], [[0.1]]):
        with pytest.raises(ValueError, match="Invalid probabilities"):
            predict(fit, q, SPECS, {"P3": lambda f, g, v=invalid: v})


def test_blend_only_strict_winners_and_floor_fallback():
    g = pd.DataFrame(
        {"sign": [-1, 1], "weight": [1.0, 1.0], **{k: [0.5, 0.5] for k in FLOORS}}
    )
    g["a"] = [0.8, 0.2]
    g["b"] = [0.6, 0.4]
    g["c"] = [0.5, 0.5]
    w = _blend(g, {k: k for k in "abc"})
    assert w == pytest.approx({"a": 0.8 / 1.4, "b": 0.6 / 1.4})
    assert _blend(g, {"c": "c"}) == {"P0.uniform": 1.0}


def test_metrics_weighted_calibration_and_confidence():
    x = synthetic().iloc[:3].copy()
    x["sign"] = [1, -1, 1]
    x["p_neg"] = [0.9, 0.9, 0.2]
    x["prior_answers"] = [0, 0, 5]
    m, risk, cold = metrics(x)
    assert m["ece"] == pytest.approx(0.3)
    assert m["brier"] == pytest.approx(0.225)
    assert m["risk80"] == 0.25
    assert risk.risk.tolist() == [0.5, 0.25]
    assert cold.questions.tolist() == [1, 0, 0, 1]
    assert "log_loss_episode_id_low" not in m


def test_train_strata_and_pin_guards(tmp_path):
    x = synthetic()
    with pytest.raises(ValueError, match="TRAIN"):
        check(x.assign(split="test"))
    with pytest.raises(ValueError, match="Stratify"):
        nested(x.assign(medium=x.episode_id), SPECS, {})
    with pytest.raises(ValueError, match="unit"):
        check(x.assign(q_embedding=[np.zeros(2)] * len(x)))
    (tmp_path / "ingest-v2/freeze-01").mkdir(parents=True)
    (tmp_path / "ingest-v2/freeze-01/registry.json").write_text("bad")
    with pytest.raises(ValueError, match="Changed DEV"):
        load_dev(tmp_path, tmp_path, tmp_path)


def test_scoreboard_run(tmp_path):
    pytest.importorskip("decode_predict.dynamic_paths")
    report(synthetic(), ROOT, tmp_path / "trial", dev=False)
    table = pd.read_csv(tmp_path / "trial/scoreboard.csv")
    assert table.path.nunique() == 10
    assert table.loc[table.path != "P5", "ceiling_share"].notna().all()
    assert table.loc[table.path == "P5", "log_loss"].isna().all()


def test_support_only(tmp_path):
    with pytest.raises(ValueError, match="Only synthetic"):
        report(
            synthetic().assign(attribution_method="publisher_label"),
            ROOT,
            tmp_path,
            dev=False,
        )
    report(synthetic().iloc[:8], ROOT, tmp_path / "support", dev=True)
    assert not (tmp_path / "support/predictions.csv").exists()
    assert pd.read_csv(tmp_path / "support/scoreboard.csv").log_loss.isna().all()
