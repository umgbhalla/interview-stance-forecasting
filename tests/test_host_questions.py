from pathlib import Path

import pyarrow.parquet as pq
import pytest

from decode_predict import questions as q
from decode_predict.host_audit import audit_stats, summarize
from decode_predict.transform import model


def test_publisher_boundaries():
    lines = [
        "HOST: Was it fun?",
        "BEN AFFLECK, ACTOR: Yes.",
        "GUEST: Why?",
        "AFFLECK: It was exciting.",
        "HOST: Right.",
        "AFFLECK: Exactly.",
        "HOST: Why?  AFFLECK: leaked text",
        "AFFLECK: Last.",
    ]
    turns = [
        {"episode_id": "x", "turn_id": i, "text": lines[j].split(": ")[1]}
        for i, j in enumerate([1, 3, 5, 7])
    ]

    def pair(overrides):
        return list(q.publisher_pairs(lines, turns, ["HOST"], overrides, {}))

    direct = pair({})
    assert direct[0] == (0, "Was it fun?", "direct", 1)
    assert direct[1][0] is direct[3][0] is None
    assert direct[2][2] == "statement"
    assert pair({1: 0})[1] == (0, "Was it fun?", "reviewed", 3)
    with pytest.raises(ValueError, match="precede"):
        pair({0: 4})
    with pytest.raises(ValueError, match="Unverified host"):
        pair({1: 2})


def test_caption_trims_mixed_speaker_and_rejects_answer_overlap():
    lines = ["previous words Why", "that one? Because", "answer"]
    src = {"id": "x", "lines": [2, 3]}
    assert q.caption_question(lines, src, [0, 2, 15, 28]) == "Why that one?"
    with pytest.raises(ValueError, match="overlaps"):
        q.caption_question(lines, src, [0, 3, 0, 10])
    with pytest.raises(ValueError, match="boundary"):
        q.caption_question(lines, src, [0, 2, 0, 100])


def test_masked_question_only(monkeypatch):
    def check(root, provider, prompt, fields):
        assert "SPEAKER" in prompt and "PERSON" in prompt
        assert "Alice" not in prompt and "Bob" not in prompt
        assert set(fields) == {"topic", "target", "anchor_words"}
        return {"topic": "other", "target": "unspecified"}

    monkeypatch.setattr(model, "ask", check)
    cfg = {"name": "Alice", "aliases": [], "mask_names": "Bob", "topics": ["film"]}
    assert (
        q.tag(None, cfg, "Alice, what about Bob?")["masked_question"]
        == "SPEAKER, what about PERSON?"
    )


def test_frozen_host_hash_required_before_tagging(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = {"subject": "x", "sources": []}
    monkeypatch.setattr(q, "frozen_ingest", lambda *a: ([], [], {}, "pinned"))
    with pytest.raises(ValueError, match="alignment changed"):
        q.prepare(cfg, {"sha256": "wrong"})


def test_align_never_copies_answer_topic_or_accepts_future():
    turn = {
        "episode_id": "e",
        "turn_id": 1,
        "date": "2001-01-01",
        "text": "Great!",
        "source": "publisher_label",
        "status": "direct",
        "question_id": "e:q:1",
        "question": "Why?",
    }
    row = {
        "source_id": "e:1:0",
        "episode_id": "e",
        "date": turn["date"],
        "attribution_method": turn["source"],
        "span_start": 0,
        "span_end": 6,
        "quote": "Great!",
        "topic": "secret",
        "stance": 2,
    }
    (pair,) = q.align([turn], [row])
    assert pair["sign"] == 1 and "topic" not in pair
    for bad in (
        {"source_id": "future:1:0"},
        {"date": "2099-01-01"},
        {"quote": "wrong"},
    ):
        with pytest.raises(ValueError, match="nontraining"):
            list(q.align([turn], [{**row, **bad}]))


def test_sign_audit_and_drift():
    audit = [
        {"stance": "-2", "sonnet_stance": "-1", "reextracted_stance": ""},
        {"stance": "0", "sonnet_stance": "1", "reextracted_stance": "0"},
    ]
    stats = audit_stats(audit)
    assert stats["sonnet"]["same_sign"] == 1 and stats["sonnet"]["exact"] == 0
    assert stats["reextracted"]["usable"] == 1
    values = summarize(
        [
            {"date": "2004-11-01", "episode_id": "a", "sign": -1},
            {"date": "2005-02-01", "episode_id": "b", "sign": 0},
        ]
    )
    assert values["periods"]["2000-2004"]["negative_share"] == 1
    assert values["periods"]["2005-2009"]["negative_share"] == 0


def test_local_masked_inputs():
    root = Path("data/raw/ben-affleck")
    if not (root / "host_inputs.parquet").exists():
        pytest.skip("Local masked questions unavailable")
    inputs = pq.read_table(root / "host_inputs.parquet")
    assert set(inputs.column_names) == {
        "date",
        "episode_id",
        "question_id",
        "masked_question",
        "topic",
        "target",
        "attribution_method",
    }
    assert len(inputs) == len(set(inputs["question_id"].to_pylist())) == 119


def test_local_host_tables():
    root = Path("data/raw/ben-affleck")
    if not (root / "host_records.parquet").exists():
        pytest.skip("Local host answers unavailable")
    inputs = pq.read_table(root / "host_inputs.parquet")
    rows = pq.read_table(root / "host_records.parquet").to_pylist()
    assert set(inputs["question_id"].to_pylist()) == {r["question_id"] for r in rows}
    assert len(inputs) == len({r["question_id"] for r in rows}) == 119
    assert len(rows) == len({r["source_id"] for r in rows}) == 195
    assert all(
        r["status"] in q.ELIGIBLE and r["question"] and r["answer"] for r in rows
    )
    assert all(
        r["host_index"] < r["answer_index"]
        for r in pq.read_table(root / "host_turns.parquet").to_pylist()
        if r["status"] in q.ELIGIBLE
    )
