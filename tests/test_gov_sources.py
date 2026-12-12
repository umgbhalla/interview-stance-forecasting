import csv
from hashlib import sha256

import pytest

from decode_predict import gov_sources as gov


def test_stage_binds_source_bytes_once(tmp_path, monkeypatch):
    manifest = tmp_path / "derived/manifest.csv"
    for name in gov.SOURCES:
        (tmp_path / name).write_bytes(name.encode() + b"\xff")
    digest = sha256(gov.manifest_bytes(tmp_path)).hexdigest()
    monkeypatch.setattr(gov, "MANIFEST_SHA256", digest)
    gov.stage(tmp_path, manifest)
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({row["id"] for row in rows}) == 5
    assert all(row["attribution_method"] == "publisher_label" for row in rows)
    assert all(row["date"] < "2025-04-17" for row in rows)
    assert rows[0]["date"] == "2010-11-30"
    assert rows[2]["date"] == "2012-12-19"
    assert rows[2]["sha256"] == sha256(b"112hhrg79557.htm\xff").hexdigest()
    with pytest.raises(FileExistsError):
        gov.stage(tmp_path, manifest)
    (tmp_path / "csis.pdf").write_bytes(b"new")
    with pytest.raises(ValueError, match="Source"):
        gov.stage(tmp_path, tmp_path / "other.csv")
    assert not (tmp_path / "other.csv").exists()


def test_panel_review_bridges_other_guest_but_never_attributes_them():
    from decode_predict.gov_qa import PANEL_LABEL, pairs, parse

    text = (
        "MR. AFFLECK: Opening.\nMS. HOST: What changed?\n"
        "MR. GUEST: My answer.\nMR. AFFLECK: A new\npolicy.\n"
        "MS. HOST: Right.\nMR. AFFLECK: And more.\n"
    )
    turns = list(parse(text, PANEL_LABEL))
    assert text[turns[3].start : turns[3].end] == "A new\npolicy."

    def reviewed(links):
        return list(pairs("panel", "2010-01-01", turns, {"MS. HOST"}, links))

    rows = reviewed({1: None, 4: 2, 7: 2})
    assert [r["question_id"] for r in rows] == [None, "panel:q:2", "panel:q:2"]
    assert rows[0]["question"] is None
    assert rows[1]["text"] == "A new policy."
    for bad in ({1: None, 4: 3, 7: 2}, {1: None, 4: 6, 7: 2}, {1: None, 4: 2}):
        with pytest.raises(ValueError):
            reviewed(bad)


def test_hearing_labels_skip_mentions():
    from decode_predict.gov_qa import GPO_LABEL, parse

    text = (
        "    The Chairman. Mr. Affleck, why?\n"
        "    Mr. Affleck. Yes.\n    I heard Mr. Affleck.\n"
        "    Senator Guest. Next.\n"
    )
    assert [(t.label, t.text) for t in parse(text, GPO_LABEL)] == [
        ("The Chairman", "Mr. Affleck, why?"),
        ("Mr. Affleck", "Yes. I heard Mr. Affleck."),
        ("Senator Guest", "Next."),
    ]


def test_release_required_before_reading_raw(tmp_path, monkeypatch):
    from datetime import date

    def read(key, approved, cutoff=date(2025, 4, 17)):
        return gov.read_train_source(
            key, approved=approved, cutoff=cutoff, root=tmp_path, directory=tmp_path
        )

    target = "gov-csis"
    with pytest.raises(ValueError, match="approved"):
        read(target, set())
    with pytest.raises(ValueError, match="approved"):
        read("gov-podcast-2026-10-06", {"gov-podcast-2026-10-06"})
    expected = b"synthetic panel"
    manifest = (
        f"id,date,sha256\n{target},2010-11-30,{sha256(expected).hexdigest()}\n".encode()
    )
    file = tmp_path / "manifest.csv"
    file.write_bytes(manifest)
    monkeypatch.setattr(
        gov, "INVENTORY_SHA256", {file.name: sha256(manifest).hexdigest()}
    )
    with pytest.raises(ValueError, match="Outside TRAIN"):
        read(target, {target}, date(2010, 11, 30))
    path = tmp_path / "csis.pdf"
    path.write_bytes(expected)
    assert read(target, {target}) == expected
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source bytes"):
        read(target, {target})
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="inventory"):
        read(target, {target})


def test_occasion_uses_only_primary_metadata(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from decode_predict import gov_context

    primary = [
        {
            "id": key,
            "date": "2011-03-08",
            "date_basis": "cover",
            "url": "https://example.org/" + key,
            "format": kind,
        }
        for key, kind in [("gov-one", "panel"), ("gov-two", "congressional_hearing")]
    ]
    monkeypatch.setattr(
        gov_context,
        "inventory",
        lambda directory: {
            "manifest.csv": primary,
            "sealed-podcast-leads.csv": [{}],
            "hearing-alias-candidates.csv": [{}],
        },
    )
    path = tmp_path / "contexts.parquet"
    table = gov_context.candidates(tmp_path)
    pq.write_table(table, path)
    restored = pq.read_table(path)
    assert restored.equals(table)
    assert "appearance_id" not in restored.column_names
    assert restored["episode_id"].to_pylist() == ["gov-one", "gov-two"]
    assert restored["medium"].to_pylist() == ["talk", "testimony"]
    for row in restored.to_pylist():
        assert row["occasion"] == "advocacy"
        assert row["initiated_by"] == "event_driven"
        assert row["host_stance_prior"] == "neutral"
        assert (
            row["release_date"]
            is row["days_to_release"]
            is row["trigger_event"]
            is None
        )
