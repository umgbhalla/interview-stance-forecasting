import numpy as np
import pandas as pd
import pytest

from decode_predict.p8 import EFFECTS, IdealPoint
from decode_predict.path_report import synthetic


def test_episode_integral_and_future_drift():
    x = synthetic()
    fit = x.iloc[:40]
    model = IdealPoint(fit, 0.25)
    old = model.q.iloc[:1]
    new = old.assign(episode_id="new", question_id="q_new")
    a, d = model.covariance(old)
    b, e = model.covariance(new)
    assert (a - b)[0, 0] == pytest.approx(EFFECTS["episode_id"] ** 2)
    np.testing.assert_allclose(d, e)
    model.innovation_variance = 0.125
    future = new.assign(date="2010-01-01")
    later = new.assign(date="2012-01-01")
    cross, diag = model.covariance(future)
    c, v = model.covariance(later)
    np.testing.assert_allclose(cross, c)
    assert (v - diag).item() == pytest.approx(0.25)
    with pytest.raises(ValueError):
        model.predict(old)


def test_prefix_only_and_unit_question_mass():
    x = synthetic()
    fit = x.iloc[:40].copy()
    q = x.iloc[40:].copy()
    model = IdealPoint(fit, 0.25)
    p = model.predict(q)
    assert ((p > 0) & (p < 1)).all()
    np.testing.assert_array_equal(p, model.predict(q.assign(sign=-1, answer="unused")))
    repeat = pd.concat(
        [fit, fit.assign(source_id=fit.source_id + "-dup")], ignore_index=True
    )
    repeat["weight"] /= 2
    np.testing.assert_allclose(p, IdealPoint(repeat, 0.25).predict(q))
    assert model.pca.n_samples_ == fit.question_id.nunique()
    assert model.innovation_variance >= 0


def test_fit_can_select_nonzero_walk_for_synthetic_shift():
    x = synthetic()
    year = x.episode_id.str[1:].astype(int)
    x["date"] = (2000 + year).astype(str) + "-01-01"
    x["sign"] = np.where(year < 10, -1, 1)
    assert IdealPoint(x, 0.25).innovation_variance > 0
