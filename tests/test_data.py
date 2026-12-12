import numpy as np
import pyarrow.parquet as pq
import pytest

from decode_predict.fixtures import fixtures
from decode_predict.ingest import caption_lines
from decode_predict.split import freeze
from decode_predict.transform import extract, pipeline
from decode_predict.transform.model import masked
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
