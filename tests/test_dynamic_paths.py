import numpy as np
import pandas as pd
import pytest

from decode_predict.dynamic_paths import _design, _kernel, p3, p4
from decode_predict.negativity import HierarchicalNegativity


def sample():
    fit = pd.DataFrame(
        {
            "episode_id": list("abcd"),
            "question_id": list("ABCD"),
            "date": ["2000-01-01"] * 2 + ["2020-01-01"] * 2,
            "ref_topic_parent": ["E01", "E02"] * 2,
            "ref_topic_leaf": ["E01.1", "E02.1"] * 2,
            "occasion": ["talk", "talk", "news", "news"],
            "weight": 4.0,
            "sign": [1, -1, -1, 1],
        }
    )
    q = fit.drop(columns=["sign", "weight"]).assign(
        date="2021-01-01", episode_id="x", question_id=list("WXYZ")
    )
    return fit, q


def test_occasion_signature_and_parent_pooling():
    fit, q = sample()
    p = p3(fit, q)
    assert p[0] < 0.5 < p[2] and p[3] < 0.5 < p[1]
    changed = q.iloc[[2] * 3].copy()
    changed["ref_topic_leaf"] = ["E01.1", "E01.2", "P03.1"]
    changed["ref_topic_parent"] = ["E01", "E01", "P03"]
    known, sibling, unseen = p3(fit, changed)
    assert known > sibling > unseen
    assert unseen == pytest.approx(0.5)
    np.testing.assert_allclose(p, p3(fit, q.assign(date="2050-01-01")))


def test_walk_updates_recent_direction_and_integrates_future_variance():
    fit, q = sample()
    p = p4(fit, q)
    assert p[0] > 0.5 > p[1]
    np.testing.assert_allclose(
        p, p4(fit.drop(columns="occasion"), q.assign(occasion="ignored"))
    )
    reversed_order = p4(fit.assign(date=fit.date[::-1].to_numpy()), q)
    assert reversed_order[0] < 0.5 < reversed_order[1]
    far = p4(fit, q.assign(date="2060-01-01"))
    assert 0.5 < far[0] < p[0]
    assert p[1] < far[1] < 0.5
    # With the same signed counts the occasion path cannot detect this reversal.
    np.testing.assert_allclose(p3(fit.assign(occasion="x"), q), 0.5, atol=1e-10)


def test_walk_covariance_is_brownian_and_parent_only_has_no_duplicate_leaf():
    fit, _ = sample()
    x = _design(fit.assign(ref_topic_leaf=fit.ref_topic_parent), walk=True)
    k, d = _kernel(x, x, walk=True)
    assert k[0, 2] == pytest.approx(1.5**2 + 0.75**2)
    assert k[2, 3] == pytest.approx(1.5**2)
    assert d[2] - d[0] == pytest.approx(20 * 0.25**2)
    np.testing.assert_allclose(d, np.diag(k))


@pytest.mark.parametrize("fn", [p3, p4])
def test_causal_weighted_queries(fn):
    fit, q = sample()
    p = fn(fit, q)
    assert p.shape == (4,) and np.all((p > 0) & (p < 1))
    np.testing.assert_allclose(fn(pd.concat([fit, fit]).assign(weight=2.0), q), p)
    np.testing.assert_allclose(fn(fit.iloc[::-1], q.iloc[::-1]), p[::-1])
    np.testing.assert_allclose(
        fn(fit, q.assign(answer_topic_leaf="P16", sign=1, stance=1, answer="ignore")), p
    )
    np.testing.assert_allclose(
        fn(fit, q.rename(columns={"ref_topic_leaf": "topic"})), p
    )
    np.testing.assert_allclose(fn(fit.iloc[:0], q), 1 / 3)
    assert fn(fit, q.iloc[:0]).shape == (0,)
    for bad in [
        fit.assign(split="test"),
        fit.assign(weight=-1),
        fit.assign(sign=2),
        fit.assign(episode_id="one"),
    ]:
        with pytest.raises(ValueError):
            fn(bad, q)
    for bad in [
        q.assign(episode_id="a"),
        q.assign(question_id="A"),
        q.assign(date=fit.date.max()),
    ]:
        with pytest.raises(ValueError, match="disjoint"):
            fn(fit, bad)


def test_weighted_laplace_matches_replicated_rows():
    k = np.array([[3.0, 2.0], [2.0, 3.0]])
    y = np.array([1.0, 0.0])
    idx = np.array([0, 0, 0, 1])
    evidence, a, _ = HierarchicalNegativity._laplace(k, y, np.array([3.0, 1.0]))
    repeated, b, _ = HierarchicalNegativity._laplace(k[np.ix_(idx, idx)], y[idx])
    assert evidence == pytest.approx(repeated)
    np.testing.assert_allclose(k @ a, k[:, idx] @ b)
