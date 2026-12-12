import numpy as np
import pandas as pd
import pytest

from decode_predict.ceiling_report import write_ceiling_report
from decode_predict.cv import folds


def cohort():
    n = 12
    x = pd.DataFrame(
        {
            "source_id": range(n),
            "question_id": range(n),
            "episode_id": range(n),
            "appearance_id": range(n),
            "date": pd.date_range("2010-01-01", periods=n).astype(str),
            "tour_id": np.arange(n) // 2,
            "medium": ["print", "talk"] * 6,
            "topic": "E01",
            "split": "train",
            "sign": [1, -1] * 6,
            "item_id": "one",
            "match_type": "SAME_ITEM",
            "mode": "own",
            "polarity": [1, -1] * 6,
        }
    )
    p = pd.concat(
        [
            v.assign(fold=i, fit_end=f.date.max(), p_neg=0.5)
            for i, (f, v) in enumerate(folds(x, x.date, min_train_dates=5), 1)
        ],
        ignore_index=True,
    )
    return x, pd.concat(
        [
            p.assign(model="a", pred_sign=3, pred_stance=p.sign * 2),
            p.assign(model="b", pred_sign=-p.sign, pred_stance=p.sign),
        ],
        ignore_index=True,
    )


def test_report_aligns_direction_and_forces_only_abstentions(tmp_path):
    x, p = cohort()
    write_ceiling_report(x, p, tmp_path)
    result = pd.read_csv(tmp_path / "ceiling-shares.csv").set_index("model")
    assert result.at["a", "ceiling_share"] == 1
    assert result.at["b", "ceiling_share"] == 0
    assert result.at["a", "pairs"] == result.at["b", "pairs"] > 0
    assert result.at["retest", "pairs"] == 6
    assert (tmp_path / "cold-start.png").stat().st_size > 0
    assert (
        pd.read_csv(tmp_path / "variance-components.csv")
        .status.eq("insufficient crossing")
        .all()
    )


def test_no_match_keeps_all_models_and_no_imputation(tmp_path):
    x, p = cohort()
    write_ceiling_report(x.assign(match_type="RELATED"), p, tmp_path)
    result = pd.read_csv(tmp_path / "ceiling-shares.csv")
    assert set(result.model) == {"a", "b", "retest"}
    assert result.ceiling_share.isna().all()
    assert result.status.eq("no matched pairs").all()
    with pytest.raises(ValueError, match="TRAIN"):
        write_ceiling_report(x.assign(split="test"), p, tmp_path)


def test_zero_agreement_and_invalid_abstention(tmp_path):
    x, p = cohort()
    write_ceiling_report(x.assign(polarity=1), p, tmp_path)
    s = pd.read_csv(tmp_path / "ceiling-shares.csv")
    assert s.status.eq("zero retest agreement").all()
    assert s.ceiling_share.isna().all()
    with pytest.raises(ValueError, match="forced ordinal"):
        write_ceiling_report(x, p.assign(pred_stance=3), tmp_path)
