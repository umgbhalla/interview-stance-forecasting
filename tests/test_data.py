import numpy as np
import pyarrow.parquet as pq
import pytest

from decode_predict.fixtures import fixtures
from decode_predict.ingest import caption_lines
from decode_predict.split import freeze
from decode_predict.transform import extract, pipeline
from decode_predict.transform.model import CHECK, masked
from decode_predict.transform.tables import links, write_tables


def test_split(tmp_path):
    m = [
        {"id": str(i), "date": f"2024-01-0{min(i, 4)}", "sha256": str(i)}
        for i in range(1, 6)
    ]
    path = tmp_path / "s"
    split, digest = freeze(m[::-1], path)
    assert split["held_out"] == ["4", "5"]
    assert freeze(m, path)[1] == digest
    m[2]["sha256"] = "x"
    with pytest.raises(ValueError):
        freeze(m, path)


def test_rolling_captions():
    assert caption_lines("WEBVTT\n00:00 --> 00:01\nA<c> B</c>\nA B\nC") == ["A B", "C"]


def test_mask_and_span(monkeypatch):
    cfg = {
        "name": "Alice Smith",
        "aliases": ["Alice"],
        "mask_names": "Bob",
        "topics": ["example"],
    }
    assert masked("ALICE SMITH and Bob", cfg) == "SPEAKER and PERSON"
    row = {
        "episode_id": "x",
        "date": "2020-01-01",
        "source_id": "x:1:100",
        "chunk": "Alice: I really like this!",
        "offset": 100,
    }
    answer = {"valid": True, "quote": "I really like this!"}
    monkeypatch.setattr(extract, "ask", lambda *a: answer)
    result = extract.extract(None, cfg, row, "stub")
    assert result["span_start"] == 107 and result["span_end"] == 126
    answer["quote"] = "I really like this."
    with pytest.raises(ValueError, match="invalid span"):
        extract.extract(None, cfg, row, "stub")


def test_train_gate(monkeypatch, tmp_path):
    cfg = {"topics": list(range(30))}
    split = {"train": ["x"], "held_out": ["y"]}

    def intercept(root, cfg, rows):
        assert rows == [{"episode_id": "x"}]
        raise RuntimeError("train only")

    monkeypatch.setattr(pipeline, "run_extraction", intercept)
    with pytest.raises(RuntimeError, match="train only"):
        pipeline.transform(
            cfg,
            tmp_path,
            tmp_path,
            split,
            [],
            [{"episode_id": "x"}, {"episode_id": "y"}],
        )
    with pytest.raises(ValueError):
        write_tables(tmp_path, [{"split": "held_out"}], None)


def test_fixture_contracts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixtures(0)

    def table(name):
        return pq.read_table(tmp_path / "data/fixtures" / f"{name}.parquet").to_pylist()

    assert len(table("t1")) == 12 and len(table("t3")) == 24
    assert all(r["count"] == 4 for r in table("t2"))
    assert table("questions")[-1]["covered"] is False
    assert table("t4")[3]["nearest_source_id"] == "e0:0:0"
    rows = table("t4")[:2]
    rows[1]["date"] = rows[0]["date"]
    assert list(links(rows, np.eye(2)))[1]["nearest_source_id"] is None


def test_train_extension(tmp_path):
    from decode_predict.transform.cluster import training_texts

    held = [{"id": "h", "date": "2024-10-01", "sha256": "h"}]
    train = [
        {"id": str(i), "date": f"2024-0{i}-01", "sha256": str(i)} for i in range(1, 9)
    ]
    old, _ = freeze(train[:4] + held, tmp_path / "old")
    current, _ = freeze(train + held, tmp_path / "current", ["h"])
    assert current["held_out"] == old["held_out"] == ["h"]
    records = [{"episode_id": "1", "quote": "old"}]
    turns = [
        {"episode_id": "h", "text": "hidden" * 25},
        {"episode_id": "7", "text": "new" * 40},
    ]
    assert training_texts(old, current, records, turns) == ["old", "new" * 40]
    with pytest.raises(ValueError, match="prior training"):
        training_texts(old, current, turns, turns)
    train[-1]["date"] = held[0]["date"]
    with pytest.raises(ValueError, match="cutoff"):
        freeze(train + held, tmp_path / "bad", ["h"])


def test_rose_excludes_clips_and_host(tmp_path):
    from decode_predict.ingest import rose

    (tmp_path / "x.meta").write_text(
        '<title>Interview</title><i>Monday 10/06/2014</i><div class="transcript" data-url="example"></div>'
    )
    (tmp_path / "x.html").write_text(
        '<dl><dd><a href="/guests/3">Guest</a><span data-time="1000">clip</span><span data-time="2000">answer</span></dd><dd><a href="/guests/4">Host</a><span data-time="3000">host</span></dd></dl>'
    )
    result = rose(tmp_path, {"id": "x", "guest": 3, "seconds": [2, 4], "url": "unused"})
    assert result[-1] == ["answer"] and result[2].isoformat() == "2014-10-06"


def test_chunk_offsets():
    text = ("A clear sentence about directing. " * 30).strip()
    rows = list(
        extract.chunks(
            [{"date": "2020-01-01", "episode_id": "a", "turn_id": 1, "text": text}]
        )
    )
    assert len(rows) > 1
    for r in rows:
        assert text.startswith(r["chunk"], r["offset"])
        assert len(r["chunk"]) <= 260


def test_agreement_counts_abstentions():
    row = {"model": pipeline.BULK, "topic": "a", "stance": 1}
    checks = [row, {**row, "topic": "b"}, {**row, "stance": 0}, None]
    assert pipeline.agreement([row] * 4, checks) == {
        "sample": 4,
        "usable": 3,
        "topic": 2,
        "stance": 2,
        "both": 1,
    }
    with pytest.raises(ValueError, match="Haiku"):
        pipeline.agreement([{**row, "model": CHECK}], [row])


def test_evidence_screen_is_blind(monkeypatch):
    def check(root, model, prompt, fields):
        assert "Alice" not in prompt and "Bob" not in prompt
        assert "SPEAKER" in prompt and "PERSON" in prompt
        assert "hidden label" not in prompt and "hidden review" not in prompt
        return {"supported": False}

    monkeypatch.setattr(extract, "ask", check)
    cfg = {"name": "Alice", "aliases": [], "mask_names": "Bob"}
    record = {
        "quote": "I like Bob",
        "topic": "hidden label",
        "sonnet_topic": "hidden review",
    }
    assert not extract.supported(None, cfg, {"chunk": "Alice: I like Bob"}, record)


def test_classifiers_receive_identical_blinded_input(monkeypatch):
    calls = []

    def check(root, model, prompt, fields):
        calls.append((model, prompt, fields))
        return {"topic": "test", "stance": 1}

    monkeypatch.setattr(extract, "ask", check)
    cfg = {
        "name": "Alice",
        "aliases": [],
        "mask_names": "Bob",
        "context_mask_names": "Craig",
        "topics": ["test"],
    }
    row = {"text": "Alice on Craig. I like Bob."}
    record = {
        "quote": "I like Bob.",
        "span_start": 16,
        "span_end": 27,
        "topic": "secret label",
        "stance": 2,
    }
    for model in (pipeline.BULK, CHECK):
        extract.classify(None, cfg, row, record, model)
    assert calls[0][0] != calls[1][0] and calls[0][1:] == calls[1][1:]
    prompt = calls[0][1]
    assert "I like PERSON." in prompt and "SPEAKER on PERSON" in prompt
    assert all(word not in prompt for word in ("Alice", "Bob", "Craig", "secret label"))


def test_publisher_track_rebuilds_neighbors_and_summaries(tmp_path):
    from decode_predict.transform.tables import write_tracks

    rows = [
        {
            "source_id": f"{i}:0:0",
            "date": f"2020-01-0{i}",
            "episode_id": str(i),
            "topic": "film",
            "quote": "I like this film",
            "span_start": 0,
            "span_end": 16,
            "question": "Film?",
            "axis1": 1,
            "axis2": 0,
            "reason1": "",
            "reason2": "",
            "stance": i - 1,
            "hedge": False,
        }
        for i in (1, 2, 3)
    ]
    sources = {"1": "publisher_label", "2": "caption_excerpt", "3": "publisher_label"}
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    write_tracks(tmp_path, rows, vectors, sources)
    primary = tmp_path / "publisher"

    def get(path, name):
        return pq.read_table(path / f"{name}.parquet").to_pylist()

    for name in ("t1", "t3", "t4"):
        assert all(
            r["attribution_method"] == sources[r["episode_id"]]
            for r in get(tmp_path, name)
        )
        assert {r["episode_id"] for r in get(primary, name)} == {"1", "3"}
    assert get(primary, "t2")[0]["count"] == 2
    assert get(tmp_path, "t4")[-1]["nearest_source_id"] == "2:0:0"
    assert get(primary, "t4")[-1]["nearest_source_id"] == "1:0:0"
    with pytest.raises(ValueError, match="attribution"):
        write_tracks(tmp_path, rows, vectors, {**sources, "2": "unknown"})


def test_topic_revision_is_blind_and_train_only(tmp_path, monkeypatch):
    from decode_predict.transform import topics

    cfg = {
        "name": "Alice",
        "aliases": [],
        "mask_names": "Bob",
        "topic_boundaries": "Pick one.",
        "topics": ["film", "career"],
        "topic_revision": "2.1",
    }
    rows = [
        {
            "episode_id": "e",
            "source_id": f"e:{i}:0",
            "quote": "I like Bob",
            "span_start": 0,
            "span_end": 10,
            "topic": "film",
            "stance": 2,
        }
        for i in range(101)
    ]
    turns = [
        {
            "episode_id": "e",
            "turn_id": i,
            "text": "I like Bob",
            "source": "publisher_label" if i != 100 else "caption_excerpt",
        }
        for i in range(101)
    ]
    ids = [r["source_id"] for r in rows[:50]]

    def blind(root, model, prompt, fields):
        assert "Bob" not in prompt and "PERSON" in prompt and "film" not in prompt
        assert list(fields) == ["topic"]
        return {"topic": "career"}

    monkeypatch.setattr(
        "decode_predict.transform.pilot.tag_review",
        lambda *a: {k: a[5](k) for k in a[2]},
    )
    monkeypatch.setattr(topics, "ask", blind)
    result = topics.compare(tmp_path, cfg, rows, turns, ids, {"e"})
    assert [r["source_id"] for r in result if r["sample"] == "audit"] == ids
    assert sum(r["sample"] == "publisher_check" for r in result) == 50
    assert result[-1]["sonnet_topic"] is None
    with pytest.raises(ValueError, match="training records"):
        topics.compare(tmp_path, cfg, rows, turns, ids, {"other"})
    rows[0]["quote"] = "fabrication"
    with pytest.raises(ValueError, match="span"):
        topics.compare(tmp_path, cfg, rows, turns, ids, {"e"})
