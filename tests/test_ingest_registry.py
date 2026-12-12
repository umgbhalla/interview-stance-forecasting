from hashlib import sha256

import pytest

from decode_predict.ingest_registry import CUTOFF, V1, approved_ids, freeze, partition


def row(name, day, tour):
    return {
        "id": name,
        "lane": "gov",
        "file": "gov/manifest.csv",
        "date": day,
        "tour_id": tour,
        "sha256": "f" * 64,
        "sealed": False,
    }


def test_crossing_tour_moves_as_a_unit():
    a = row("a", "2025-04-16", "tour")
    b = row("b", "2025-04-17", "tour")
    c = row("c", "2025-04-16", "different")
    assert partition([b, c, a]) == {"train": ["c"], "held_out_v2": ["a", "b"]}
    for rows in [
        [a, a],
        [{**a, "sha256": ""}],
        [{**a, "sealed": True}],
        [{**a, "tour_id": ""}],
    ]:
        with pytest.raises(ValueError):
            partition(rows)


def test_frozen_membership_and_source_bytes(tmp_path):
    p = tmp_path / "manifest.csv"
    p.write_text("id\na\nb\n")
    entries = [row("a", "2020-01-01", "old"), row("b", "2026-01-01", "late")]
    reg = {
        "sources": [
            {
                "lane": "gov",
                "file": "gov/manifest.csv",
                "sha256": sha256(p.read_bytes()).hexdigest(),
            }
        ],
        "original_split_sha256": V1,
        "cutoff_exclusive": CUTOFF.isoformat(),
        "candidates": entries,
        **partition(entries),
    }
    path = tmp_path / "registry.json"
    pin = freeze(path, reg)
    assert approved_ids(path, "gov", p, expected=pin) == {"a"}
    with pytest.raises(ValueError, match="digest"):
        approved_ids(path, "gov", p)
    with pytest.raises(ValueError, match="changed"):
        freeze(path, {**reg, "train": ["b"]})
    p.write_text("id\nb\n")
    with pytest.raises(ValueError, match="Unregistered"):
        approved_ids(path, "gov", p, expected=pin)
