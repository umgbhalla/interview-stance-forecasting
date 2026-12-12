import numpy as np
import pytest

from decode_predict.p7 import Prefix, history, probability, train
from decode_predict.path_report import synthetic


def test_strict_history_question_weight_and_no_query_updates():
    x = synthetic()
    features = history(x, x)
    assert features.iloc[0].overall_rate == pytest.approx(1 / 3)
    y = x.copy()
    y.loc[y.date == y.date.min(), "sign"] = -1
    assert history(y, y).iloc[4].overall_rate == pytest.approx(3.5 / 4.5)
    assert features.iloc[4].gap_days == 14
    assert history(x.iloc[:4], x.iloc[4:]).iloc[4].gap_days == 28
    assert features.iloc[4].leaf_count == 1
    assert history(x, x.assign(ref_topic_leaf="missing")).leaf_count.eq(0).all()


def test_prefix_only_and_both_models():
    x = synthetic()
    x["q_embedding"] = x.q_embedding.map(lambda v: np.pad(v, (0, 379)))
    prefix = Prefix(x.iloc[:40])
    basis = prefix.pca.components_.copy()
    query = x.iloc[40:].copy()
    z = prefix.query(query)
    np.testing.assert_array_equal(
        z, prefix.query(query.assign(sign=-1, answer="forbidden"))
    )
    np.testing.assert_array_equal(basis, prefix.pca.components_)
    assert np.all(z[:, 29:32] == 0)
    with pytest.raises(ValueError, match="earlier"):
        prefix.query(x.iloc[:1])
    for key in [("P7a", 2, 0.03, 5), ("P7b", 8, 1.0)]:
        p = probability(train(prefix, key, 11), z)
        assert p.shape == (len(query),)
        assert np.all((p >= 0) & (p <= 1))
