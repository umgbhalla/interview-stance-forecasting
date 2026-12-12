import numpy as np
import pandas as pd
import pytest

from decode_predict.cv import folds
from decode_predict.retest import cold_start, observations, retest, variance_components


def records():
    return pd.DataFrame(
        {
            "episode_id": list("abcdefgh"),
            "appearance_id": list("abcdefgh"),
            "tour_id": list("aabbccdd"),
            "medium": ["print", "junket"] * 4,
            "item_id": list("aabbccdd"),
            "date": [
                "2010-01-01",
                "2010-03-02",
                "2010-04-01",
                "2010-04-02",
                "2010-05-01",
                "2010-05-02",
                "2010-06-01",
                "2010-08-01",
            ],
            "mode": "own",
            "match_type": "SAME_ITEM",
            "sign": [1, -1, -1, -1, 1, -1, 1, 1],
            "polarity": [1, -1, 1, 1, 1, 1, 1, 1],
            "split": "train",
        }
    )


def test_retest_aligns_signs_and_limits_lag_and_coverage():
    x = records()
    calls = x.iloc[[1, 5]][["episode_id", "item_id", "split"]].assign(
        model="ridge", forced_sign=[1, -1]
    )
    result = retest(x, calls).set_index("model")
    assert result.at["retest", "pairs"] == 3
    assert result.at["retest", "agreement"] == pytest.approx(2 / 3)
    assert result.at["retest", "kappa"] == pytest.approx(0.4)
    assert result.at["ridge", "pairs"] == 2
    assert result.at["ridge", "ceiling_share"] == 2
    with pytest.raises(ValueError, match="TRAIN"):
        retest(x.assign(split="test"))


def test_retest_no_unresolved_or_dependent_pairs():
    x = records()
    y = pd.concat([x, x.iloc[[0]].assign(sign=-1)])
    y.loc[y.item_id == "b", "mode"] = "reported"
    result = retest(y).iloc[0]
    assert (
        result.conflicts == 1 and result.pairs == 1 and np.isnan(result.agreement_low)
    )
    with pytest.raises(ValueError, match="deduplicated"):
        observations(x.assign(appearance_id="duplicate"))
    with pytest.raises(ValueError, match="No independent"):
        retest(x.assign(match_type="SAME_CONSTRUCT"))


def test_variance_components_need_crossed_design():
    x = records()
    with pytest.raises(ValueError, match="Unidentifiable"):
        variance_components(x)
    crossed = pd.concat(
        [x.assign(item_id=k, sign=v, polarity=1) for k, v in enumerate([-1, 0, 1])],
        ignore_index=True,
    )
    result = variance_components(crossed).set_index("component")
    assert result.at["item_id", "share"] == pytest.approx(1)
    assert result["share"].sum() == pytest.approx(1)
    assert variance_components(crossed.assign(sign=1))["share"].isna().all()


def test_cold_start_counts_fit_questions_only_and_reports_unresolved():
    n = 12
    rows = pd.DataFrame(
        {
            "episode_id": range(n),
            "question_id": range(n),
            "source_id": range(n),
            "date": pd.date_range("2015-01-01", periods=n).astype(str),
            "tour_id": range(n),
            "sign": 1,
            "topic": ["old"] * 5 + ["new"] * 7,
            "item_id": "a",
            "match_type": "SAME_ITEM",
            "split": "train",
        }
    )
    rows.loc[5, "match_type"] = "RELATED"
    rows = pd.concat([rows.iloc[:1].assign(source_id=30), rows], ignore_index=True)
    pred = pd.concat(
        [
            valid.assign(fold=k, fit_end=fit.date.max(), p_neg=0.25, model="drift")
            for k, (fit, valid) in enumerate(
                folds(rows, rows.date, min_train_dates=5), 1
            )
        ],
        ignore_index=True,
    )
    pred = pred.drop(columns=["topic", "item_id", "split", "match_type"])
    result = cold_start(rows, pred).set_index("prior")
    assert result.loc["0", "questions"] == pred.fold.eq(1).sum()
    assert result.loc["0", "log_loss"] == pytest.approx(-np.log(0.75))
    assert (
        cold_start(rows, pred, key="item_id")
        .set_index("prior")
        .loc["unresolved", "questions"]
        == 1
    )
    with pytest.raises(ValueError, match="outer"):
        cold_start(rows, pred.assign(fold=9))
