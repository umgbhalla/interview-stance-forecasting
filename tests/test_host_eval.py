import numpy as np
import pandas as pd
import pytest

from decode_predict.cv import folds
from decode_predict.host_eval import evaluate_predictions
from decode_predict.score import cluster_weights
from decode_predict.tabular import TabularTwin, build_t2


def test_balanced_whole_episodes_and_ties():
    t = pd.DataFrame({"episode_id": list("aabbcdefghi"), "date": list("11223345678")})
    t["question_id"] = t.index
    groups = list(folds(t, t.date))
    assert [len(v) for _, v in groups] == [2, 2, 3]
    for fit, valid in groups:
        assert set(fit.episode_id).isdisjoint(valid.episode_id)
        assert fit.date.max() < valid.date.min()
    with pytest.raises(ValueError, match="one date"):
        list(folds(t.assign(episode_id="one"), t.date))


def test_t2_excludes_same_episode_and_date_and_ages_snapshot():
    t = pd.DataFrame(
        {
            "episode_id": ["a", "a", "b", "c"],
            "date": ["2020-01-01"] * 3 + ["2020-01-03"],
            "topic": ["a", "a", "a", "b"],
            "stance": [1, -2, -1, 2],
            "hedge": False,
        }
    )
    table = build_t2(t)
    assert table.examples["count"].eq(0).all()
    m = TabularTwin("tree")
    m.fit(table)
    q = pd.DataFrame(
        {"topic": ["a", "a", "b"], "date": ["2020-01-04", "2020-01-09", "2020-01-09"]},
        index=[2, 2, 0],
    )
    assert m._snapshot(q).recency.tolist() == [3, 8, 6]
    assert m.final.recency.tolist() == [2, 0]
    with pytest.raises(ValueError, match="one date"):
        build_t2(t.assign(episode_id="a"))


def test_sign_scoring_and_cluster_pairing():
    rows = pd.DataFrame(
        {
            "episode_id": ["a", "a", "b", "c"],
            "source_id": list("abcd"),
            "question_id": ["x", "x", "y", "z"],
            "sign": [-1, -1, 0, 1],
            "stance": [-2, -1, 0, 1],
            "weight": [0.5, 0.5, 1, 1],
            "p_neg": 0.5,
            "pred_sign": [-1, -1, 0, 3],
            "pred_stance": [-2, -1, 0, 1],
            "model": "drift",
        }
    )
    w = cluster_weights(rows.episode_id)
    assert np.array_equal(w[:, 0], w[:, 1])
    assert np.all(w[:, 1:].sum(axis=1) == 3)
    scores, loo = evaluate_predictions(pd.concat([rows, rows.assign(model="copy")]))
    s = scores[scores.model == "copy"].set_index("metric")
    assert s.loc["log_loss", "score"] == pytest.approx(np.log(2))
    assert s.loc["brier", "score"] == 0.25
    for key in ("sign_macro_f1", "balanced_accuracy", "coverage"):
        assert s.loc[key, "score"] == pytest.approx(2 / 3)
    assert (s[["delta", "low", "high"]] == 0).all().all()
    assert loo.omitted_episode.nunique() == 3
    with pytest.raises(ValueError, match="excluded"):
        evaluate_predictions(rows.assign(model="hybrid-tree"))
