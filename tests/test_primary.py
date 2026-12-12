import numpy as np
import pandas as pd
import pytest

from decode_predict.primary import (
    Decision,
    Prefix,
    calibrate,
    coverage_matched,
    decide,
    nested_cv,
    select,
)


def fixture():
    rows = []
    for i, date in enumerate(pd.date_range("2010-01-01", periods=10, freq="90D")):
        for j in range(2):
            sign = (i + j) % 3 - 1
            rows.append(
                {
                    "question_id": f"{i}-{j}",
                    "episode_id": str(i),
                    "source_id": f"{i}/{j}",
                    "date": str(date.date()),
                    "stance": sign,
                    "sign": sign,
                    "weight": 1.0,
                    "topic": str(j),
                    "q_target_type": "issue",
                    "q_relationship": "professional",
                    "q_framing": "friendly",
                    "q_format": "news",
                    "q_length": 3 + i,
                    "q_embedding": np.array([1.0, float(j)]),
                    "q_controversy": bool(j),
                }
            )
    return pd.DataFrame(rows)


def test_calibration_and_coverage():
    t = fixture().iloc[:5].copy()
    t["sign"] = [-1, -1, 1, 0, 1]
    p = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.4, 0.3, 0.3],
            [0.1, 0.2, 0.7],
            [0.15, 0.6, 0.25],
            [0.3, 0.1, 0.6],
        ]
    )
    d = calibrate(t, p, 0.01)
    assert d == Decision(0.01, 0.4, 0.6)
    out = decide(d, p, np.ones((len(p), 5)))
    assert out.pred_sign.tolist() == [-1, 3, 1, 0, 1]
    assert out.p_neg.tolist() == p[:, 0].tolist()
    tied = t.assign(model="drift", p_neg=0.3, p_zero=0.2, p_pos=0.5, pred_stance=1)
    assert (coverage_matched(tied).pred_sign == 3).sum() == 1


def test_prefix_keeps_same_date_labels_out_and_refuses_overlap():
    rows = fixture()
    fit = rows.iloc[:10].copy()
    renamed = fit.copy()
    renamed.loc[8:, "stance"] = renamed.loc[8:, "sign"] = 1
    a, b = Prefix(fit), Prefix(renamed)
    np.testing.assert_allclose(a.numeric(fit), b.numeric(fit))
    with pytest.raises(ValueError, match="later"):
        a.forecast(fit.assign(date="2030-01-01"))
    with pytest.raises(ValueError, match="training"):
        Prefix(fit.assign(split="held-out"))
    # A one-sign prefix retains three finite output probabilities.
    probs, _ = Prefix(fit.assign(sign=1, stance=1)).forecast(rows.iloc[10:])
    for p in probs.values():
        assert (p > 0).all()
        np.testing.assert_allclose(p.sum(axis=1), 1)


def test_nested_selection_and_outer_labels(monkeypatch):
    from decode_predict.transform import model

    monkeypatch.setattr(
        model, "client", lambda: pytest.fail("no provider in prediction")
    )
    rows = fixture()
    p, grid = nested_cv(rows)
    assert set(p.model) == {"selected", "logistic", "drift"}
    assert (p.date > p.fit_end).all()
    assert grid.groupby("fold").selected.sum().eq(1).all()
    changed = rows.copy()
    changed.loc[changed.date >= p.date.min(), ["sign", "stance"]] = 1
    p2, grid2 = nested_cv(changed)
    pd.testing.assert_frame_equal(grid.query("fold==1"), grid2.query("fold==1"))
    for k in ("p_neg", "p_pos", "p_zero", "tau", "threshold", "pred_sign"):
        np.testing.assert_equal(
            p.loc[p.fold == 1, k].values, p2.loc[p2.fold == 1, k].values
        )
    choices, scores = select(rows)
    best = min(scores, key=lambda k: scores[k]["loss"])
    limit = scores[best]["loss"] + scores[best]["se"]
    assert choices["selected"].choice == next(
        k for k in scores if scores[k]["loss"] <= limit
    )


def test_frozen_fit_replays_selected_predictions():
    from decode_predict.primary import freeze

    rows = fixture()
    fit, valid = rows.iloc[:16], rows.iloc[16:]
    fit = fit.assign(q_format=np.where(fit.sign < 0, "news", "promo"))
    choices, _ = select(fit)
    primary, challenger = freeze(fit, choices)
    for model in (primary, challenger):
        pred = model.predict(valid)
        assert pred.p_neg.between(0, 1).all()
        pd.testing.assert_frame_equal(
            pred, model.predict(valid.assign(sign=-1, stance=-2))
        )
        with pytest.raises(ValueError):
            model.predict(fit)


def test_outer_validation_also_rejects_held_out_and_bad_weights():
    rows = fixture().assign(split="train")
    rows.loc[19, "split"] = "held-out"
    with pytest.raises(ValueError, match="training"):
        nested_cv(rows)
    with pytest.raises(ValueError, match="weights"):
        nested_cv(fixture().assign(weight=2))


def test_next_b3_prior_and_distinct_votes():
    from decode_predict.next_stage import b3

    fit = fixture().iloc[:2].copy()
    other = fit.iloc[[0]].assign(sign=1)
    fit = pd.concat([fit, other], ignore_index=True)
    query = fixture().iloc[[4]]
    np.testing.assert_allclose(b3(fit, query, 10), [[1 / 3.5, 1.5 / 3.5, 1 / 3.5]])
    np.testing.assert_allclose(b3(fit.iloc[:0], query, 3), [[1 / 3] * 3])
    with pytest.raises(ValueError, match="earlier"):
        b3(fit, fit.iloc[[0]], 3)


def test_next_stage_selects_only_in_prefix_and_resamples_tours():
    from decode_predict.host_eval import evaluate_predictions
    from decode_predict.next_stage import comparisons, next_cv

    rows = (
        fixture()
        .assign(ref_topic_parent="E01", ref_is_policy=False)
        .drop(columns=["q_relationship", "q_framing", "q_controversy"])
    )
    tours = pd.DataFrame(
        {"episode_id": list("0123456789"), "tour_id": list("aabbccddee")}
    )
    outer, scores = next_cv(rows, tours)
    assert set(outer.model) == {"drift", "content", "logistic", "selected"}
    assert set(outer.loc[outer.model == "content", "choice"]) <= {
        "knn-10",
        "knn-5",
        "knn-3",
    }
    assert outer.date.gt(outer.fit_end).all()
    assert set(scores.cluster) == {"episode_id", "tour_id"}
    assert outer.tour_id.nunique() < outer.episode_id.nunique()
    expected, _ = evaluate_predictions(outer.assign(episode_id=outer.tour_id))
    actual = scores[scores.cluster == "tour_id"][expected.columns].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(expected, actual)
    assert set(comparisons(outer.assign(tour_id="one")).cluster) == {"episode_id"}
    with pytest.raises(ValueError, match="tour assignment"):
        next_cv(rows, tours.iloc[:-1])
    altered = rows.copy()
    altered.loc[altered.date == rows.date.max(), ["sign", "stance"]] = 1
    again, _ = next_cv(altered, tours)
    pd.testing.assert_frame_equal(
        outer.drop(columns=["sign", "stance"]), again.drop(columns=["sign", "stance"])
    )


def test_train_tour_map():
    from pathlib import Path

    from decode_predict.host_eval import sha

    path = Path("configs/tours/ben-affleck.csv")
    assert (
        sha(path) == "49df5b674af06f139b9dcfc1ffc39bbe2153cc41ad8f5871e251643726505e39"
    )
    tours = pd.read_csv(path).set_index("episode_id", verify_integrity=True)
    assert len(tours) == 47
    assert tours.loc[["p3", "p90", "p10"], "tour_id"].nunique() == 1
    assert tours.tour_id.eq("way-back").sum() == 8
