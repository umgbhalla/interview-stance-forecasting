import numpy as np
import pandas as pd
import pytest

from decode_predict.typed_train import TAGS, load_questions, screen


def test_typed_inputs_exclude_out_of_scope_and_unresolved_questions():
    q = pd.DataFrame(
        {
            "question_id": list("abcd"),
            "episode_id": "train",
            "date": "2000-01-01",
            "attribution_method": "publisher_label",
            "masked_question": "Which [FILM]?",
            "ref_target_type": "film",
            "ref_topic_parent": ["E01", "X02", "N02", "E02"],
            "ref_topic_leaf": ["E01.1", "X02", "N02", "E02.2"],
            "ref_is_policy": False,
        }
    )
    f = (
        q[["question_id", *TAGS]]
        .iloc[:3]
        .assign(
            q_length=2,
            q_format="promo",
            eligible_v3=[True, False, False],
            q_embedding=list(np.eye(3, 384)),
        )
    )
    ids = ["a", "b", "c"]
    result = screen(q, f, ids, ["train"])
    assert result.question_id.tolist() == ["a"]
    assert result.topic.tolist() == ["E01.1"]
    assert result.q_target_type.tolist() == ["film"]
    assert "masked_question" not in result
    with pytest.raises(ValueError, match="registered"):
        screen(q.assign(answer="leak"), f, ids, ["train"])
    with pytest.raises(ValueError, match="TRAIN"):
        screen(q, f, ids, ["other"])
    with pytest.raises(ValueError, match="eligibility"):
        screen(q, f.assign(eligible_v3=True), ids, ["train"])
    with pytest.raises(ValueError, match="reference"):
        screen(q, f.assign(ref_target_type="wrong"), ids, ["train"])
    with pytest.raises(ValueError, match="embeddings"):
        screen(q, f.assign(q_embedding=list(np.zeros((3, 384)))), ids, ["train"])


def test_refuse_changed_v3_before_reading_parquet(tmp_path):
    (tmp_path / "host_inputs_v3.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Registration mismatch"):
        load_questions(tmp_path, tmp_path)
