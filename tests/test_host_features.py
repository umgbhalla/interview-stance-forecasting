import json

import numpy as np
import pandas as pd
import pytest

from decode_predict import host_features as hf


def test_only_host_words_reach_both_encoders(monkeypatch, tmp_path):
    frame = pd.DataFrame([{k: "FORBIDDEN" for k in hf.INPUT}])
    frame["masked_question"] = "What did you make?"

    def tag(root, model, prompt, fields):
        assert prompt == hf.PROMPT + json.dumps("What did you make?")
        return {**{k: v[0] for k, v in hf.TAGS.items()}, "q_controversy": False}

    def encode(texts):
        assert texts == ["What did you make?"]
        return [[1.0, 0.0]]

    monkeypatch.setattr("decode_predict.transform.pilot.tag_review", lambda *a: None)
    monkeypatch.setattr(hf, "ask", tag)
    monkeypatch.setattr(hf, "embed", encode)
    features, _ = hf.extract_features(frame, tmp_path)
    assert features.q_length.tolist() == [4]
    assert set(features) == {"question_id", *hf.FIELDS, "q_embedding", "q_length"}
    for field in [
        "answer",
        "text",
        "quote",
        "stance",
        "question",
        "sign",
        "gold_stance",
        "topic_from_answer",
    ]:
        with pytest.raises(ValueError, match="schema"):
            hf.extract_features(frame.assign(**{field: "LEAK"}), tmp_path)


def test_exact_cosine_distinct_questions_and_strict_episodes():
    history = pd.DataFrame(
        {
            "question_id": ["a", "a", "b", "c", "d", "e", "f"],
            "episode_id": ["a", "a", "b", "c", "held", "e", "f"],
            "date": ["2020-01-01"] * 5 + ["2020-01-02", "2020-01-03"],
            "q_embedding": [[1, 0], [1, 0], [1, 1], [0, 100], [1, 0], [1, 0], [1, 0]],
            "sign": [-1, 1, -1, 1, 1, 1, 1],
        }
    )
    queries = pd.DataFrame(
        {
            "question_id": ["q", "z"],
            "episode_id": ["held", "z"],
            "date": ["2020-01-02", "2019-01-01"],
            "q_embedding": [[1, 0], [1, 0]],
        }
    )
    p = hf.knn_negativity(history, queries, k=2)
    assert p[0] == 0.75 and np.isnan(p[1])
    history.loc[4:, "sign"] = -1
    np.testing.assert_equal(p, hf.knn_negativity(history, queries, k=2))
    with pytest.raises(ValueError, match="schema"):
        hf.knn_negativity(history, queries.assign(answer="LEAK"))
    with pytest.raises(ValueError, match="schema"):
        hf.knn_negativity(history.assign(quote="LEAK"), queries)
    with pytest.raises(ValueError, match="Inconsistent"):
        hf.knn_negativity(history.assign(episode_id=list("abcdefg")), queries)


def test_screen_before_tagging(tmp_path):
    from hashlib import sha256

    raw = json.dumps({"train": ["t"], "held_out": ["h"]}).encode()
    (tmp_path / "splits.json").write_bytes(raw)
    cfg = {"split_sha256": sha256(raw).hexdigest()}
    inputs = pd.DataFrame(
        [
            {**dict.fromkeys(hf.INPUT, "x"), "episode_id": "t", "question_id": i}
            for i in ["a", "b"]
        ]
    )
    inputs.to_parquet(tmp_path / "host_inputs.parquet")
    inputs.assign(source_id=["1", "2"], answer="LEAK").to_parquet(
        tmp_path / "host_labels.parquet"
    )
    (tmp_path / "audit-design-train-host-v1.csv").write_text(
        "source_id,weight\nx,543\n"
    )
    with pytest.raises(ValueError, match="scope"):
        hf.screened_inputs(cfg, tmp_path, tmp_path)
    inputs.assign(source_id=["x", "y"], answer="LEAK").to_parquet(
        tmp_path / "host_labels.parquet"
    )
    assert hf.screened_inputs(cfg, tmp_path, tmp_path).question_id.tolist() == ["a"]
    inputs.assign(episode_id="h").to_parquet(tmp_path / "host_inputs.parquet")
    with pytest.raises(ValueError, match="frozen"):
        hf.screened_inputs(cfg, tmp_path, tmp_path)


def test_host_file_access_is_question_only(tmp_path, monkeypatch):
    from hashlib import sha256

    raw = json.dumps({"train": ["t"], "held_out": ["h"]}).encode()
    (tmp_path / "splits.json").write_bytes(raw)
    (tmp_path / "audit-design-train-host-v1.csv").write_text(
        "source_id,answer\nx,NEVER\n"
    )

    def read(path, columns=None):
        if path.name == "host_inputs.parquet":
            return pd.DataFrame([{**dict.fromkeys(hf.INPUT, "x"), "episode_id": "t"}])
        assert path.name == "host_labels.parquet"
        assert set(columns) == {
            "source_id",
            "question_id",
            "episode_id",
            "date",
            "attribution_method",
        }
        return pd.DataFrame([{**dict.fromkeys(columns, "x"), "episode_id": "t"}])

    monkeypatch.setattr(pd, "read_parquet", read)
    assert (
        len(
            hf.screened_inputs(
                {"split_sha256": sha256(raw).hexdigest()}, tmp_path, tmp_path
            )
        )
        == 1
    )
