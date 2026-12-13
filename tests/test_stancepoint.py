from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from decode_predict import stancepoint as sp


def fixture():
    rows = [
        ("a", "a1", "i", "2022-01-01", "oppose"),
        ("a", "shared", "i", "2023-01-01", "mixed"),
        ("a", "shared", "i", "2023-01-01", "neutral"),
        ("b", "b1", "i", "2021-01-01", "support"),
        ("b", "shared", "j", "2022-01-01", "neutral"),
        ("b", "b1", "i", "2024-01-01", "mixed"),
        ("b", "b2", "j", "2025-01-01", "support"),
        ("c", "c1", "i", "2020-01-01", "oppose"),
    ]
    return pd.DataFrame(rows, columns=[*sp.UNIT, "date", "stance"]).assign(
        statement=range(len(rows))
    )


def test_strict_cutoffs_purge_shared_recording_and_reweight_prefix():
    history, test = sp.split(fixture())
    assert set(history.person) == {"a", "b"}
    assert set(history.recording) == {"a1", "b1"}
    assert not set(history.recording) & set(test.recording)
    (early, a), (late, b) = list(sp.windows(history, test))
    assert a.weight.tolist() == [0.5, 0.5]
    assert early.date.max() < a.date.min() < late.date.max() < b.date.min()
    assert early.loc[early.recording == "b1", "weight"].tolist() == [1.0]
    assert late.loc[late.recording == "b1", "weight"].tolist() == [0.5, 0.5]
    for fit in [early, late]:
        np.testing.assert_allclose(fit.groupby(sp.UNIT).weight.sum(), 1)


def test_prior_math_and_prediction_guards():
    fit, test = next(sp.windows(*sp.split(fixture())))
    s = sp.losses(fit, test)
    np.testing.assert_allclose(s.four_prior, np.log(6))
    np.testing.assert_allclose(s.binary_prior, np.log(4))
    np.testing.assert_allclose(s.four_uniform, np.log(4))
    p = sp.predict(fit, test)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_allclose(p, sp.predict(fit, test.assign(stance="support")))
    assert np.all(p > 0)
    for invalid in [test.assign(date=fit.date.max()), test.assign(recording="b1")]:
        with pytest.raises(ValueError, match="disjoint"):
            sp.predict(fit, invalid)


def test_annual_walk_is_independent_by_person():
    q = pd.DataFrame(
        {"person": ["a", "a", "b"], "item": ["i", "j", "i"], "year": [2022, 2024, 2022]}
    )
    k = sp.covariance(q, q, 2020)
    assert k[0, 1] == 1.5**2 + 0.75**2 + 2 * 0.25**2
    assert k[0, 2] == 1.5**2 + 0.75**2


def test_aggregate_only_and_reproducible():
    x = fixture()
    result, counts = sp.evaluate(x)
    assert counts["test_people"] == 2 and counts["test_units"] == 2
    assert not set(sp.UNIT) & set(result)
    assert len(result) == 4
    pd.testing.assert_frame_equal(
        result, sp.evaluate(x.sample(frac=1, random_state=1))[0]
    )
    for bad in [pd.concat([x, x]), x.assign(stance="invalid"), x.assign(statement=1)]:
        with pytest.raises(ValueError):
            sp.split(bad)


def test_pinned_csv(tmp_path):
    p = tmp_path / "in.zip"
    with ZipFile(p, "w") as z:
        z.writestr(sp.CSV, "unregistered")
    with pytest.raises(ValueError, match="Kaggle"):
        sp.load(p)


def test_item_prior_distinct_from_person_and_unseen_uniform():
    fit, test = next(sp.windows(*sp.split(fixture())))
    p, binary = sp.frequencies(fit, test, "item")
    np.testing.assert_allclose(p[0], [0.375, 0.375, 0.125, 0.125])
    np.testing.assert_allclose(binary, 0.5)
    p, binary = sp.frequencies(fit, test.assign(item="new"), "item")
    np.testing.assert_allclose(p, 0.25)
    np.testing.assert_allclose(binary, 0.5)


def test_last_fifth_rounds_up_and_ties_never_split():
    x = fixture().iloc[:7].copy()
    x["person"] = "a"
    x["recording"] = range(7)
    x["date"] = [f"2020-01-{i:02}" for i in (1, 2, 3, 4, 5, 5, 6)]
    history, held = sp.split(x)
    assert history.date.dt.day.tolist() == [1, 2, 3, 4]
    assert held.date.dt.day.tolist() == [5, 5, 6]
