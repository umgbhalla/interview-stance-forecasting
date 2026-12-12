import pandas as pd
import pytest

from decode_predict.path_report import synthetic
from decode_predict.stance_train import KEYS, join_v1


def inputs():
    q = synthetic().iloc[:1].assign(answer="forbidden", sign=-1)
    labels = pd.concat([q[KEYS]] * 6, ignore_index=True).assign(
        source_id="turn",
        stance_n=range(1, 7),
        stance_id=[f"turn:s:{i}" for i in range(1, 7)],
        sign=pd.array([0, 1, None, -1, -1, -1], dtype="Int64"),
        accepted=pd.array([True, True, True, False, True, None], dtype="boolean"),
        off_target=[False, False, False, False, True, False],
        confidence=["weak", "strong", None, None, "strong", None],
        extractor="forbidden",
        vote_1="forbidden",
    )
    return labels, q


def test_stance_join_keeps_neutral_and_drops_unresolved():
    labels, q = inputs()
    rows = join_v1(labels, q)
    assert list(rows.source_id) == ["turn:s:1", "turn:s:2"]
    assert list(rows.sign) == [0, 1]
    assert list(rows.confidence) == ["weak", "strong"]
    assert list(rows.weight) == [0.5, 0.5]
    assert rows.turn_id.eq("turn").all()
    assert not {"answer", "vote_1", "extractor", "accepted"} & set(rows)


def test_stance_join_refuses_ambiguous_identity_and_unmatched_features():
    labels, q = inputs()
    for bad in [
        labels.assign(stance_n=1),
        labels.assign(stance_id="duplicate"),
        labels.assign(split="test"),
        labels.assign(date="2025-04-17"),
        labels.assign(accepted="False"),
        labels.assign(confidence="unknown"),
    ]:
        with pytest.raises(ValueError):
            join_v1(bad, q)
    with pytest.raises(ValueError, match="Missing host"):
        join_v1(labels, q.assign(attribution_method="other"))
    with pytest.raises(pd.errors.MergeError):
        join_v1(labels, pd.concat([q, q]))


@pytest.mark.parametrize(
    "field,value",
    [("model_eligible", False), ("topic_excluded", True), ("status", "unresolved")],
)
def test_screen_before_question_weights(field, value):
    labels, questions = inputs()
    labels["model_eligible"] = True
    labels["topic_excluded"] = False
    labels["status"] = "resolved"
    labels.loc[0, field] = value
    rows = join_v1(labels, questions)
    assert rows.source_id.tolist() == ["turn:s:2"]
    assert rows.weight.tolist() == [1.0]
