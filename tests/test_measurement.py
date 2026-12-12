import numpy as np
import pandas as pd
import pytest

from decode_predict.cv import folds
from decode_predict.measurement import compare_modes, measurement_report

MEDIA = ("medium", "junket", "talk")
ATTR = ("attribution_method", "caption_excerpt", "publisher_label")


def fixture():
    n = 12
    rows = pd.DataFrame(
        {
            "split": "train",
            "question_id": range(n),
            "source_id": range(n),
            "episode_id": range(n),
            "appearance_id": range(n),
            "item_id": "same",
            "tour_id": np.arange(n) // 2,
            "date": pd.date_range("2001-01-01", periods=n).astype(str),
            "sign": [-1, 1] * 6,
            "polarity": 1,
            "topic": "E01.1",
            "match_type": "SAME_ITEM",
            "mode": "own",
            "medium": ["junket", "talk"] * 6,
            "attribution_method": ["caption_excerpt", "publisher_label"] * 6,
        }
    )
    return rows


def test_tour_randomization_and_polarity():
    x = fixture()
    result = compare_modes(x, *MEDIA)
    assert result["p_value"] == pytest.approx(2 / 64)
    assert result["delta_neg"] == 1 and result["delta_pos"] == -1
    x["polarity"] = [-1, 1] * 6
    assert compare_modes(x, *ATTR)["p_value"] == 1
    duplicated = pd.concat([x, x], ignore_index=True)
    assert compare_modes(duplicated, *MEDIA)["pairs"] == 6
    assert np.isnan(compare_modes(x.iloc[:2], *MEDIA)["p_value"])
    assert compare_modes(x.assign(match_type="RELATED"), *MEDIA)["pairs"] == 0
    with pytest.raises(ValueError, match="TRAIN"):
        compare_modes(x.assign(split="held_out"), *MEDIA)


def test_no_pooling_of_unmatched_or_remote_pairs():
    x = fixture()
    x.loc[x.medium == "talk", "date"] = "2003-04-01"
    assert compare_modes(x, *MEDIA)["status"] == "no matched pairs"
    x = fixture().assign(item_id=range(12))
    assert compare_modes(x, *MEDIA)["pairs"] == 0


def test_report_restricts_accuracy_and_keeps_full_forecast_scope(tmp_path):
    rows = fixture()
    pred = pd.concat(
        [
            valid.assign(
                fold=k, fit_end=fit.date.max(), model="drift", p_neg=0.5, pred_sign=1
            )
            for k, (fit, valid) in enumerate(
                folds(rows, rows.date, min_train_dates=5), 1
            )
        ],
        ignore_index=True,
    )
    grades = rows.assign(
        canonical_sign=rows.sign, grade=np.where(rows.sign < 0, "contested", "A")
    )

    def write(g):
        measurement_report(rows, pred, g, tmp_path, contrasts=[MEDIA, ATTR])

    write(grades)
    accuracy = pd.read_csv(tmp_path / "accuracy-ab.csv").iloc[0]
    assert accuracy.accuracy == 1 and accuracy.questions == pred.sign.eq(1).sum()
    assert pd.read_csv(tmp_path / "retest.csv").iloc[0].pairs == 6
    assert pd.read_csv(tmp_path / "cold-start.csv").answers.sum() == 2 * len(pred)
    write(grades.assign(grade="C"))
    assert pd.read_csv(tmp_path / "accuracy-ab.csv").iloc[0].questions == 0
    write(grades.assign(grade="C", canonical_sign=np.nan))
    assert pd.read_csv(tmp_path / "retest.csv").iloc[0].pairs == 0
    with pytest.raises(ValueError, match="Unverified"):
        write(grades.assign(canonical_sign=np.nan))
    with pytest.raises(ValueError, match="mismatched"):
        write(grades.iloc[:-1])
