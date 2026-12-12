import pytest

from decode_predict.print_batch import EXCLUDE, LINKS, episode, reviewed_turns
from decode_predict.print_context import PROJECTS, contexts, occasion


def test_batch_membership_and_context():
    assert len(LINKS) == 10 and len(EXCLUDE) == 12
    assert LINKS.keys() == PROJECTS.keys()
    assert not LINKS.keys() & EXCLUDE.keys()
    assert EXCLUDE["c134"] == "explicit satire"
    assert sum(len(a) for a in LINKS.values()) == 83
    assert sum(h is not None for a in LINKS.values() for h in a.values()) == 70
    assert [occasion("c081", i) for i in [-31, -30, 60, 61]] == [
        "other_unknown",
        "press_tour",
        "press_tour",
        "other_unknown",
    ]
    assert occasion("c061", 1) == "other_unknown"
    assert occasion("c128", -121) == "awards_campaign"
    row = {
        "id": "print-c151",
        "date": "2023-04-03",
        "format": "junket_transcript",
        "url": "https://example.org/",
    }
    result = contexts([row]).to_pylist()[0]
    assert result["days_to_release"] == 2
    assert result["medium"] == "junket"
    assert result["trigger_event"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        contexts([row, row])


def test_reviewed_gonzo_headings_and_continuation():
    lines = ["intro"] * 22
    for i in (6, 9, 12, 14, 16, 19):
        lines[i] = "Q: How?"
    for i in (8, 10, 13, 18, 20):
        lines[i] = "BA: Answer."
    lines[7] = lines[17] = "MD: Other."
    lines[11] = "Second part."
    html = "".join(
        f"<h5>{t}</h5>" if t.startswith("Q:") else f"<p>{t}</p>" for t in lines
    )
    pairs, parts = episode({"id": "print-c147", "date": "2021-10-12"}, html.encode())
    assert [r["host_index"] for r in pairs] == [6, 9, 12, 16, 19]
    assert pairs[1]["text"] == "Answer. Second part."
    assert [(p["block"], p["start"]) for p in parts if p["parent_index"] == 10] == [
        (10, 4),
        (11, 0),
    ]
    assert all("Other" not in r["text"] for r in pairs)


def test_reject_changed_guest_and_keep_missing_prompts():
    source = {i: (i, 0, "Ben: Agree.") for i in LINKS["c129"]}
    assert all(t.role == "subject" for t in reviewed_turns("c129", source))
    source[4] = (4, 0, "Matt: Agree.")
    with pytest.raises(ValueError, match="label"):
        reviewed_turns("c129", source)


def test_pdf_line_spans_and_repeated_panel_question(monkeypatch):
    from types import SimpleNamespace

    from decode_predict.print_batch import PDF

    starts = PDF["bafta-2013"]
    lines = [""] * 151
    for index in starts:
        if index in LINKS["bafta-2013"]:
            lines[index] = "BEN AFFLECK: Same."
        elif index in LINKS["bafta-2013"].values():
            lines[index] = "Q. Which one?"
        else:
            lines[index] = "OTHER: Other."
    lines[119] = "\fBEN AFFLECK: Same."
    lines[90] = "A. Same."
    lines[45] = "continued."
    monkeypatch.setattr(
        "decode_predict.print_batch.subprocess.run",
        lambda *a, **kw: SimpleNamespace(stdout="\n".join(lines).encode()),
    )
    pairs, parts = episode({"id": "print-bafta-2013", "date": "2013-02-10"}, b"fixture")
    assert len(pairs) == 11
    assert pairs[0]["question"] is None
    assert pairs[3]["text"] == "Same. continued."
    assert pairs[4]["question_id"] == pairs[5]["question_id"] == "print-bafta-2013:q:66"
    assert pairs[7]["question"] is None
    assert next(p for p in parts if p["index"] == 119)["start"] == len(
        "\fBEN AFFLECK: "
    )


def test_date_provenance_keeps_proxies_out_of_shared_schema():
    from decode_predict.print_context import date_sources

    rows = [
        {
            "id": key,
            "date": day,
            "url": "https://example.org",
            "format": "print_qa",
            "date_basis": basis,
        }
        for key, day, basis in [
            ("print-c061", "1997-11-01", "approximate month"),
            ("print-c081", "2016-11-06", "publication proxy"),
            ("print-c128", "2013-02-10", "ceremony date"),
        ]
    ]
    context = contexts(rows)
    dates = date_sources(rows, context).to_pylist()
    assert "date_basis" not in context.column_names
    assert [r["date_is_proxy"] for r in dates] == [True, True, False]
    assert [r["date_is_approximate"] for r in dates] == [True, False, False]
    assert not any(r["release_date_missing"] for r in dates)
    with pytest.raises(ValueError, match="provenance"):
        date_sources(rows[:-1], context)
