import pytest

from decode_predict.ingest import caption_lines
from decode_predict.split import freeze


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
