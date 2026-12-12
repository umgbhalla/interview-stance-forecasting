import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decode_predict.origins import STARTS, windows
from decode_predict.path_report import configs
from decode_predict.rolling import evaluate, fixture

SPECS = configs(Path("runs/paths"))


def test_rolling_boundaries():
    x = fixture()
    blocks = list(windows(x, STARTS))
    assert [len(v) for _, v in blocks] == [8, 16, 8, 8, 8, 8]
    for (fit, v), (nxt, _) in itertools.pairwise(blocks):
        assert fit.date.max() < v.date.min()
        assert set(fit.episode_id).isdisjoint(v.episode_id)
        assert list(nxt.source_id) == [*fit.source_id, *v.source_id]
    assert len(next(iter(windows(x, [x.date.max()])))[1]) == 4
    with pytest.raises(ValueError, match="increasing"):
        list(windows(x, STARTS[::-1]))
    with pytest.raises(ValueError, match="crosses"):
        list(windows(x.assign(appearance_id="same"), STARTS))
    with pytest.raises(ValueError, match="sealed"):
        evaluate(x, SPECS, {})
    with pytest.raises(ValueError, match="synthetic"):
        evaluate(x.assign(attribution_method="publisher"), SPECS, {}, simulate=True)


def test_pooled_recomputed_and_no_future_outcomes():
    x = fixture()
    board, p, events, risk, cold = evaluate(x, SPECS, {}, simulate=True)
    assert len(events) == 6
    assert set(risk.fold) == set(cold.fold) == set(board.fold)
    assert p.groupby("path").source_id.nunique().eq(56).all()
    assert not p.duplicated(["path", "source_id"]).any()
    selected = p[p.path == "selected"]
    pooled = board.loc[(board.fold == "pooled") & (board.path == "selected")].iloc[0]
    assert pooled.brier == pytest.approx(
        np.average((selected.p_neg - selected.sign.lt(0)) ** 2, weights=selected.weight)
    )
    x.loc[x.date.ge(STARTS[-1]), "sign"] *= -1
    _, other, after, _, _ = evaluate(x, SPECS, {}, simulate=True)
    assert events == after
    pd.testing.assert_series_equal(p.p_neg, other.p_neg)


def test_missing_window_keeps_fixed_cutoffs():
    x = fixture()
    x = x[~x.date.str.startswith("2011") & x.date.lt("2025-04-17")]
    board, p, events, _, _ = evaluate(x, SPECS, {})
    assert events[0]["status"] == "empty window"
    assert set(p.fold) == {2, 3, 4}
    assert board.loc[board.fold == "1", "log_loss"].isna().all()


def test_schedule_overlap_and_digest(tmp_path, monkeypatch):
    import json

    from decode_predict import origins

    original = tmp_path / "split.json"
    registry = tmp_path / "registry.json"
    original.write_text(json.dumps({"held_out": ["b", "c"]}))
    candidates = [
        {
            "id": key,
            "date": day,
            "tour_id": key,
            "sealed": day >= "2025-04-17",
            "sha256": "a" * 64,
        }
        for key, day in zip(
            "abcd",
            ["2010-01-01", "2025-04-17", "2026-02-04", "2025-09-11"],
            strict=True,
        )
    ]
    registry.write_text(
        json.dumps(
            {"candidates": candidates, "train": ["a"], "held_out_v2": ["b", "d", "c"]}
        )
    )
    monkeypatch.setattr(origins, "V1", origins.sha(original))
    monkeypatch.setattr(origins, "FREEZE_01", origins.sha(registry))
    plan = origins.schedule(registry, original)["windows"]
    assert [w["original_4530"] for w in plan] == [0, 0, 0, 0, 1, 1]
    assert [w["window_candidates"] for w in plan[-2:]] == [2, 1]
    assert [w["sealed"] for w in plan] == [False] * 4 + [True] * 2
    original.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        origins.schedule(registry, original)
