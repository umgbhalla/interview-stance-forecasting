import numpy as np
import pandas as pd
import pytest

from decode_predict import power
from decode_predict.risk import risk_coverage


def test_population_skill_and_swaps():
    assert power._risk(0) == pytest.approx(0.05 * 0.95)
    for skill in [0, 0.05, 0.8, 0.99]:
        assert 1 - power._risk(power.separation(skill)) / power._risk(
            power.BASE
        ) == pytest.approx(skill)
    assert power.swap_pvalues(np.array([[1] * 10, [0] * 10, [1, -1] * 5])).tolist() == [
        2 / 1024,
        1,
        1,
    ]


def test_reproducible_power_counts_single_class_trials_as_misses():
    sizes = (1,) * 10
    a = power.simulate(sizes, [0, 1], trials=2000)
    pd.testing.assert_frame_equal(a, power.simulate(sizes, [0, 1], trials=2000))
    assert a.iloc[0].two_sided_rejection < 0.05
    assert a.iloc[1].no_negatives == pytest.approx(0.95**10, abs=0.04)
    assert a.iloc[1].power == pytest.approx(1 - a.iloc[1].no_negatives)
    assert a.iloc[1].unrestricted_power == 1


def sample():
    # b and a tie. a has two conflicting annotations, b is an abstained negative.
    rows = pd.DataFrame(
        {
            "source_id": list("1234"),
            "question_id": list("baac"),
            "episode_id": list("xxxy"),
            "fold": [1, 1, 1, 2],
            "sign": [1, 1, -1, 1],
            "weight": [1, 0.5, 0.5, 1],
            "pred_sign": [3, 1, 1, 1],
            "pred_stance": [-2, 1, 1, 1],
            "p_neg": [0.8, 0.1, 0.1, 0.2],
            "p_zero": [0.1, 0.1, 0.1, 0.2],
            "p_pos": [0.1, 0.8, 0.8, 0.6],
        }
    )
    return pd.concat(
        [rows.assign(model="drift"), rows.assign(model="selected")], ignore_index=True
    )


def test_question_weighting_ties_forced_sign_and_whole_cluster_intervals():
    curves, scores = risk_coverage(sample().sample(frac=1, random_state=0))
    np.testing.assert_allclose(curves.risk, [0.5, 0.75, 0.5] * 2)
    s = scores.iloc[0]
    assert s.aurc == pytest.approx(1.75 / 3)
    assert s.coverage == pytest.approx(2 / 3)
    assert s.risk_at_target == 0.75
    assert s.brier == pytest.approx((0.64 + 0.41 + 0.04) / 3)
    assert s.brier_low == pytest.approx(0.04)
    assert s.brier_high == pytest.approx((0.64 + 0.41) / 2)
    assert s.log_loss == pytest.approx(-np.log([0.2, 0.3, 0.8]).mean())
    assert scores.brier_skill_low.eq(0).all() and scores.brier_skill_high.eq(0).all()


@pytest.mark.parametrize(
    "key,value", [("fold", 2), ("sign", -1), ("weight", 0.5), ("p_neg", 1.2)]
)
def test_invalid_or_unpaired_forecasts_rejected(key, value):
    rows = sample()
    rows.loc[4, key] = value
    with pytest.raises(ValueError):
        risk_coverage(rows)
