import re

import numpy as np
import pandas as pd
import pytest

from decode_predict import court_trees as trees


def sample():
    i = np.arange(120)
    return pd.DataFrame(
        {
            "question_id": i // 2,
            "episode_id": i // 10,
            "date": pd.date_range("2005-01-01", periods=12, freq="YS")
            .strftime("%Y-%m-%d")
            .repeat(10),
            "ref_topic_parent": "E",
            "ref_topic_leaf": np.where(i < 60, "A", "B"),
            "occasion": "advocacy",
            "medium": "print",
            "split": "train",
            "weight": 0.5,
            "sign": np.where(i < 60, -1, 1),
        }
    )


def test_no_current_or_future_signs():
    fit = sample()
    baseline = trees.design(fit, fit)
    changed = fit.copy()
    changed.loc[10:, "sign"] = 1
    pd.testing.assert_frame_equal(
        baseline.iloc[:20], trees.design(changed, changed).iloc[:20]
    )
    assert baseline.loc[0, "decayed_rate"] == pytest.approx(1 / 3)
    assert baseline.loc[10, "parent_rate"] == pytest.approx(5.5 / 6.5)
    a = trees.inputs(fit.iloc[:100], fit.iloc[100:])[1]
    b = trees.inputs(fit.iloc[:100], fit.iloc[100:].assign(sign=-1, answer="ignore"))[1]
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(ValueError):
        trees.inputs(fit, fit)
    with pytest.raises(ValueError):
        trees.design(fit.assign(split="held"), fit)


def test_cart_weighted_leaf_and_one_class():
    rows = sample()
    p, text = trees.cart(trees.inputs(rows.iloc[:110], rows.iloc[110:]))
    assert "if " in text and "else:" in text
    assert min(map(float, re.findall(r"n=([0-9.]+)", text))) >= 20
    assert np.all(p == 0)
    assert not any(name in text for name in trees.TREND)
    p, text = trees.cart(trees.inputs(rows.iloc[:70], rows.iloc[70:]))
    assert "if " not in text
    np.testing.assert_allclose(p, 30 / 35)
    p, _ = trees.cart(trees.inputs(rows.iloc[:30], rows.iloc[30:]))
    assert np.all(p == 1)


def test_forest_grouped_importance():
    rows = sample()
    batch = trees.inputs(rows.iloc[:110], rows.iloc[110:])
    p, ranks = trees.forest(batch, "P10.10.sqrt")
    assert np.isfinite(p).all() and len(p) == 10
    assert len(set(p)) == 1
    assert sum(ranks.values()) == pytest.approx(1)
    assert "ref_topic_leaf" in ranks
    assert list(ranks.values()) == sorted(ranks.values(), reverse=True)


def test_p12_adds_only_three_indicators():
    from decode_predict.framing import forest_inputs

    rows = sample().assign(invites="neutral", tone="warm", qtype="fact")
    fit, valid = (
        rows.iloc[:110],
        rows.iloc[110:].assign(invites="negative", answer="unused"),
    )
    old = trees.inputs(fit, valid)
    new = forest_inputs(fit, valid)
    for before, after in zip(old[:2], new[:2], strict=True):
        pd.testing.assert_frame_equal(before, after[before.columns])
        assert set(after) - set(before) == {
            "invites=neutral",
            "tone=warm",
            "qtype=fact",
        }
    assert not new[1]["invites=neutral"].any()
