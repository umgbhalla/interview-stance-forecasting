import numpy as np
import pandas as pd
import pytest

from decode_predict import typed_questions as tq


def test_vector_inputs_and_identity_control(monkeypatch):
    q = pd.DataFrame([{k: "x" for k in tq.KEYS + tq.CODES}] * 2, index=[3, 8])
    q["question_id"] = ["a", "b"]
    q["masked_question"] = ["Meet [ACTOR]?", "A [FILM]?"]
    q["eligible_v3"] = True
    q["q_format"] = "unknown"
    calls = []

    def embed(texts):
        calls.append(texts)
        return np.eye(2)[: len(texts)]

    monkeypatch.setattr(tq, "embed", embed)
    vectors = tq.vectors(q)
    assert calls[0] == q.masked_question.tolist()
    assert calls[1] == [tq.scramble("Meet [ACTOR]?", "a")]
    assert "[ACTOR] Name" in calls[1][0]
    assert tq.scramble("[ACTOR]", "a") != tq.scramble("[ACTOR]", "b")
    assert vectors.changed.tolist() == [True, False]
    assert vectors.q_length.tolist() == [2, 2]
    assert np.array_equal(vectors.scrambled[8], vectors.q_embedding[8])
    for key in ["answer", "sign", "target_claim", "ref_target", "notes"]:
        with pytest.raises(ValueError, match="schema"):
            tq.vectors(q.assign(**{key: "forbidden"}))
    assert len(calls) == 2


def test_typed_input_hash_and_metadata(tmp_path):
    (tmp_path / "host_inputs_v3.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unapproved"):
        tq.inputs(tmp_path, tmp_path)
    assert tq.format_code("Interview on Fox News") == "news/political"
    assert tq.format_code("Fresh Air") == "long-form"
    assert tq.format_code("Red Carpet") == "promo"
    assert tq.format_code("no signal") == "unknown"
