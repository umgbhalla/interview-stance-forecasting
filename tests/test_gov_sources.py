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


def test_named_panel_and_interruptions():
    from decode_predict.gov_qa import GPO_LABEL, PANEL_LABEL, pairs, parse

    source = (
        "JENNIFER COOKE: Why?\nBEN AFFLECK: Because.\n"
        "SENATOR JOHN KERRY (D-MA): Another speaker.\nMR. AFFLECK: Bye."
    )
    turns = list(parse(source, PANEL_LABEL))
    rows = list(
        pairs("gov-test", "2010-01-01", turns, {"JENNIFER COOKE"}, {2: 1, 4: None})
    )
    assert [r["text"] for r in rows] == ["Because.", "Bye."]
    assert [r["question"] for r in rows] == ["Why?", None]
    assert [
        t.text
        for t in parse("    Dr. Guest. Wait----\n    Mr. Affleck.--yes.", GPO_LABEL)
    ] == ["Wait----", "--yes."]


def test_freeze_rejects_unapproved_sources(monkeypatch):
    import json

    from decode_predict import gov_batch

    row = {"id": "gov-test", "date": "2010-01-01", "sha256": "abc"}
    for sealed in (True, False):
        blob = json.dumps(
            {
                "candidates": [{**row, "lane": "gov", "sealed": sealed}],
                "train": ["gov-test"],
                "held_out_v2": [],
            }
        ).encode()
        monkeypatch.setattr(gov_batch, "FREEZE", sha256(blob).hexdigest())
        with pytest.raises(ValueError, match="Changed freeze"):
            gov_batch.approved_ids(blob + b" ", [row])
        if sealed:
            with pytest.raises(ValueError, match="Unapproved"):
                gov_batch.approved_ids(blob, [row])
        else:
            assert gov_batch.approved_ids(blob, [row]) == {"gov-test"}
            with pytest.raises(ValueError, match="Unapproved"):
                gov_batch.approved_ids(blob, [{**row, "date": "2010-01-02"}])


def test_local_hearing_replay(tmp_path, monkeypatch):
    import re
    from itertools import combinations

    import pyarrow.parquet as pq

    from decode_predict import gov_batch

    if (
        not (gov.MANIFEST.parent.parent / "freeze-01/registry.json").exists()
        or not (gov.RAW / "csis.pdf").exists()
    ):
        pytest.skip("Local frozen ECI source files unavailable")
    monkeypatch.setattr(gov_batch, "RAW", tmp_path)
    # Keep the registry and inventory reads pinned. Redirect derived writes only.
    write = pq.write_table
    monkeypatch.setattr(
        pq, "write_table", lambda table, path: write(table, tmp_path / path.name)
    )
    gov_batch.main()
    answers = pq.read_table(tmp_path / "turns.parquet").to_pylist()
    provenance = pq.read_table(tmp_path / "provenance.parquet").to_pylist()
    lookup = {(r["episode_id"], r["line"]): r for r in provenance}
    assert len(lookup) == len(provenance) == 117
    sources = {
        k: (tmp_path / (k + ".txt")).read_bytes().decode() for k in gov_batch.LINKS
    }
    for p in provenance:
        source = sources[p["episode_id"]]
        # Publisher line numbers count LF only, never embedded form feeds.
        assert p["label"] in source.split("\n")[p["line"] - 1]
        assert " ".join(source[p["start"] : p["end"]].split()) == p["text"]
        assert not re.search(
            r"GRAPHIC|Prepared Statement|<script|\[The statement|\(END\)|SENATOR JOHN KERRY",
            p["text"],
        )
    for r in answers:
        k = r["episode_id"]
        a = lookup[k, r["answer_index"]]
        assert (
            a["label"].upper() in ("BEN AFFLECK", "MR. AFFLECK")
            and a["text"] == r["text"]
        )
        if r["question_id"]:
            h = lookup[k, r["host_index"]]
            assert (
                h["text"] == r["question"]
                and h["end"] < a["start"]
                and "AFFLECK" not in h["label"].upper()
            )
        else:
            assert r["question"] is None and r["host_index"] is None
    assert len(answers) == 76 and sum(bool(r["question"]) for r in answers) == 48
    assert len({r["question_id"] for r in answers if r["question"]}) == 41
    contexts = pq.read_table(tmp_path / "appearance_context.parquet").to_pylist()
    assert len({r["appearance_id"] for r in contexts}) == 5
    shingles = {}
    for k in sources:
        w = re.findall(
            r"\w+",
            " ".join(r["text"] for r in answers if r["episode_id"] == k).casefold(),
        )
        shingles[k] = {tuple(w[i : i + 5]) for i in range(len(w) - 4)}
    assert (
        max(len(a & b) / len(a | b) for a, b in combinations(shingles.values(), 2))
        < 0.30
    )
