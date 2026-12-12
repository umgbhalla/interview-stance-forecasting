from datetime import date
from hashlib import sha256

import pytest

from decode_predict.broadcast import (
    FRESH,
    labelled_turns,
    pair,
    read_sources,
    source_url,
)

ROW = {
    "id": "broadcast-CNN-1",
    "source_ids": "CNN-1",
    "date": "2001-02-03",
    "attribution_method": "publisher_label",
}


def test_exact_cnn_segment():
    assert (
        source_url(
            {
                "mediasum_id": "CNN-1",
                "url": "http://transcripts.cnn.com/TRANSCRIPTS/0102/03/i_at.09.html",
            }
        )
        == "https://transcripts.cnn.com/show/i_at/date/2001-02-03/segment/09"
    )


def test_sealed_before_io_and_source_pin(tmp_path):
    def read(**changes):
        return read_sources(
            ROW | changes, tmp_path, approved={ROW["id"]}, cutoff=date(2025, 4, 17)
        )

    with pytest.raises(ValueError, match="authorized"):
        read(date="2025-04-17")
    with pytest.raises(ValueError, match="authorized"):
        read(id="not-in-registry")
    (tmp_path / "CNN-1.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes"):
        read(sha256="missing")
    assert read(sha256=sha256(b"changed").hexdigest()) == [("CNN-1", b"changed")]


def test_followups_continuers_exclusions_and_speaker_boundaries():
    turns = [
        {"source": "CNN-1", "speaker": s, "text": t}
        for s, t in [
            ("KING, HOST", "Why?"),
            ("B. AFFLECK", "First."),
            ("KING", "Right."),
            ("B. AFFLECK", "Second."),
            ("KING", "And then?"),
            ("B. AFFLECK", "Third."),
            ("C. AFFLECK", "Why again?"),
            ("B. AFFLECK", "Fourth."),
            ("KING", "A film?"),
            ("BEN AFFLECK, ACTOR", "Dialogue"),
            ("AFFLECK", "Unlinked"),
            ("KING", "End?"),
        ]
    ]
    turns.append({"source": "CNN-2", "speaker": "AFFLECK", "text": "Separate segment"})
    rows = list(pair(ROW, turns, {"KING"}, excluded={9}, followups={4}))
    assert [r["host_index"] for r in rows] == [0, 0, 4, None, None, None]
    assert rows[0]["chain_id"] == rows[2]["chain_id"] != rows[2]["question_id"]
    assert rows[-1]["question"] is None
    assert [r["answer_index"] for r in rows] == [1, 3, 5, 7, 10, 12]


def test_source_offsets():
    html = '<div class="type-segment__transcript__inner"><p>GROSS:  Why &amp; how?</p><p>AFFLECK: Yes.</p></div>'
    lines = list(
        labelled_turns(
            [
                (FRESH, html.encode()),
                ("CNN-1", b'{"turn_index":7,"speaker":"KING","text":"Hi?"}'),
            ]
        )
    )
    assert (
        "GROSS:  Why & how?"[lines[0]["start"] : lines[0]["end"]]
        == lines[0]["text"]
        == "Why & how?"
    )
    assert lines[-1]["unit"] == 7


def test_stage_drops_clip_and_duplicate_groups_segments(tmp_path):
    import csv

    from decode_predict.broadcast import stage, write_csv

    research = tmp_path / "research"
    research.mkdir()
    cache = tmp_path / "data/raw/ben-affleck/mediasum"
    cache.mkdir(parents=True)
    local, out = tmp_path / "local", tmp_path / "out"
    local.mkdir()
    (local / f"{FRESH}.html").write_bytes(b"synthetic")
    rows = []
    for i, segment, data in [
        (1, "01", b"a"),
        (2, "02", b"a"),
        (3, "01", b"b"),
        (4, "03", None),
    ]:
        key = f"CNN-{i}"
        rows.append(
            {
                "kind": "affleck_speaker",
                "mediasum_id": key,
                "date": "2000-01-01",
                "url": f"http://transcripts.cnn.com/TRANSCRIPTS/0001/01/lkl.{segment}.html",
                "have": "no",
                "n_affleck_turns": int(bool(data)),
                "program": "Test",
                "hosts": "KING",
                "title": "Test episode",
            }
        )
        if data:
            (cache / f"{key}.jsonl").write_bytes(data)
    write_csv(research / "mediasum_affleck.csv", rows)
    stage(tmp_path, raw=local, out=out)
    with (out / "screen.csv").open() as f:
        assert [r["status"] for r in csv.DictReader(f)] == [
            "candidate",
            "same_bytes",
            "segment",
            "clip_only",
        ]
    with (out / "manifest.csv").open() as f:
        merged, fresh, sealed = csv.DictReader(f)
    assert fresh["id"] == FRESH
    assert not sealed["sha256"]
    assert merged["source_ids"] == "CNN-1 CNN-3"
    assert merged["sha256"] == sha256(b"ab").hexdigest()


def test_first_batch_follows_rerun_to_original_and_preserves_segment_groups():
    from decode_predict.broadcast import mediasum_first_batch

    screen = [
        {"id": "CNN-1", "have": "yes", "status": "candidate", "owner": "CNN-1"},
        {"id": "CNN-2", "have": "no", "status": "same_bytes", "owner": "CNN-1"},
        {"id": "CNN-3", "have": "no", "status": "clip_only", "owner": ""},
        {"id": "CNN-4", "have": "no", "status": "candidate", "owner": "CNN-4"},
        {"id": "CNN-5", "have": "no", "status": "segment", "owner": "CNN-4"},
        {"id": "CNN-6", "have": "yes", "status": "candidate", "owner": "CNN-6"},
    ]
    manifest = [
        ROW,
        {"id": "broadcast-CNN-4"},
        {"id": "broadcast-CNN-6"},
        {"id": FRESH},
    ]
    inventory = {"manifest.csv": manifest, "screen.csv": screen}
    assert mediasum_first_batch(inventory) == manifest[:2]
    with pytest.raises(ValueError, match="manifest row"):
        mediasum_first_batch(inventory | {"manifest.csv": manifest[1:]})
