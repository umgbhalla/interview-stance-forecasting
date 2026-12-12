"""Optional integration checks against local artifacts. Never run extraction."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml


@pytest.mark.parametrize("subject", sorted(Path("configs").glob("*.yaml")))
def test_local_run(subject):
    cfg = yaml.safe_load(subject.read_text())
    root = Path("data/raw") / cfg["subject"]
    out = Path("data/derived") / cfg["subject"]
    if not (root / "audit.csv").exists():
        pytest.skip("local hand-check artifacts unavailable")
    raw = (out / "splits.json").read_bytes()
    assert sha256(raw).hexdigest() == cfg["split_sha256"]
    split = json.loads(raw)
    train = set(split["train"])
    assert not train.intersection(split["held_out"])
    with (out / "manifest.csv").open() as f:
        dates = {r["id"]: r["date"] for r in csv.DictReader(f)}
    assert max(dates[k] for k in train) < min(dates[k] for k in split["held_out"])
    turns = {
        (r["episode_id"], r["turn_id"]): r["text"]
        for r in pq.read_table(root / "episodes.parquet").to_pylist()
        if r["episode_id"] in train
    }

    def read(name):
        return pq.read_table(out / (name + ".parquet")).to_pylist()

    records = {r["source_id"]: r for r in read("t1")}
    assert len(records) == len(read("t1")) == sum(r["count"] for r in read("t2"))
    assert len(read("t3")) == 2 * len(records)
    for r in [*records.values(), *read("t3")]:
        key = r["episode_id"]
        assert key in train and dates[key] == r["date"]
        text = turns[key, int(r["source_id"].split(":")[1])]
        assert text[r["span_start"] : r["span_end"]] == r["quote"]
    assert len(read("probe")) == 62
    assert len(read("t4")) == len(records)
    for q in read("t4"):
        assert q["source_id"] in records and q["question"].endswith("?")
        if q["nearest_source_id"]:
            assert records[q["nearest_source_id"]]["date"] < q["date"]
            assert -1.00001 <= q["cosine"] <= 1.00001
    with (root / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    assert len({r["source_id"] for r in audit}) == len(audit) == 50
    assert all(records[r["source_id"]]["quote"] == r["quote"] for r in audit)
    if cfg.get("taxonomy_version") == 2:
        assert split["held_out"] == cfg["frozen_held_out"]
        assert {
            r["episode_id"]
            for r in pq.read_table(root / "episodes.parquet").to_pylist()
        } == train
        assert {r["topic"] for r in audit} == {r["topic"] for r in records.values()}
        for r in audit:
            stored = records[r["source_id"]]
            assert (
                r["topic"] == stored["topic"] and int(r["stance"]) == stored["stance"]
            )
            assert r["sonnet_topic"] in [*cfg["topics"], "other"]
            assert int(r["sonnet_stance"]) in range(-2, 3)
            if r["reextracted_quote"]:
                assert (
                    r["reextracted_quote"]
                    in turns[r["episode_id"], int(r["source_id"].split(":")[1])]
                )
