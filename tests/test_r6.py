import numpy as np
import pandas as pd
import pytest

from decode_predict.host_ladder import _history
from decode_predict.r6 import join_labels


def sample():
    questions = pd.DataFrame(
        {
            "question_id": ["q1", "q2"],
            "episode_id": ["first", "second"],
            "date": ["2020-01-01", "2020-01-02"],
            "attribution_method": "publisher_label",
            "q_length": [4, 5],
            "ref_is_policy": [True, False],
            "topic": "P01.1",
            "ref_topic_parent": "P01",
            "q_target_type": "policy_or_issue",
        }
    )
    labels = questions.iloc[[1, 0, 0, 0]][
        ["question_id", "episode_id", "date", "attribution_method"]
    ].reset_index(drop=True)
    labels = labels.assign(
        source_id=["a", "b", "c", "excluded"],
        stance=[-2, 0, 2, 1],
        sign=[-1, 0, 1, 1],
        eligible_r6=[True, True, True, False],
        answer_topic_parent="X",
        answer_topic_leaf="X02",
        answer_target_changed=True,
    )
    membership = labels.iloc[:3][
        ["source_id", "question_id", "episode_id", "attribution_method"]
    ].copy()
    return questions, labels, membership


def test_only_eligible_outcomes_and_question_side_topics():
    q, y, m = sample()
    rows = join_labels(q, y, m)
    assert rows.source_id.tolist() == ["b", "c", "a"]
    assert rows.weight.tolist() == [0.5, 0.5, 1.0]
    assert rows.topic.eq("P01.1").all()
    assert not any(col.startswith("answer") for col in rows)
    changed = y.assign(
        answer_topic_parent="E", answer_topic_leaf="E01", answer_target_changed=False
    )
    pd.testing.assert_frame_equal(rows, join_labels(q, changed, m))
    bank = q.iloc[:1].assign(neg=0.0, zero=0.5)
    x = _history(bank, q.assign(q_controversy=True))
    assert x.ref_is_policy.tolist() == [1, 0]
    assert "controversy" not in x
    np.testing.assert_allclose(x.topic_zero, [1 / 3, 0.5])


@pytest.mark.parametrize(
    "field", ["source_id", "date", "attribution_method", "episode_id", "question_id"]
)
def test_wrong_alignment_fails_closed(field):
    q, y, m = sample()
    y.loc[0, field] = "other"
    with pytest.raises(ValueError, match="membership|metadata"):
        join_labels(q, y, m)


def test_unapproved_inclusion_and_duplicate_sources_rejected():
    q, y, m = sample()
    with pytest.raises(ValueError, match="membership"):
        join_labels(q, y.assign(eligible_r6=True), m)
    with pytest.raises(ValueError, match="membership"):
        join_labels(q, y, pd.concat([m, m]))
    with pytest.raises(ValueError, match="inclusion"):
        join_labels(q, y.assign(eligible_r6="False"), m)


def test_registered_ladder_on_synthetic_train():
    from decode_predict.r6 import evaluate_track
    from decode_predict.tabular import tabpfn_checkpoint

    n = 12
    ids = [f"q{i}" for i in range(n)]
    dates = pd.date_range("2001-01-01", periods=n, freq="90D").strftime("%Y-%m-%d")
    rows = pd.DataFrame(
        {
            "question_id": ids,
            "episode_id": ids,
            "source_id": ids,
            "date": dates,
            "stance": np.arange(n) % 3 - 1,
            "sign": np.arange(n) % 3 - 1,
            "weight": 1.0,
            "q_embedding": list(np.eye(n)),
            "q_format": "promo",
            "q_length": np.arange(n) + 2,
            "ref_is_policy": False,
            "ref_topic_parent": "E01",
            "topic": "E01.1",
            "q_target_type": "film",
        }
    )
    tours = pd.DataFrame({"episode_id": ids, "tour_id": np.arange(n) // 2})
    pred, scores, camp = evaluate_track(rows, tours, tabpfn_checkpoint())
    assert pred.groupby("source_id").model.nunique().eq(17).all()
    assert pred.groupby("source_id").fold.nunique().eq(1).all()
    assert pred.date.gt(pred.fit_end).all()
    assert pred.loc[pred.rung == "B4", "rule_path"].notna().all()
    assert set(scores.cluster) == {"episode_id", "tour_id"}
    assert set(camp.source_id) == set(pred.source_id)
    assert camp.pred_sign.eq(3).all() and camp.abstention_reason.ne("").all()
