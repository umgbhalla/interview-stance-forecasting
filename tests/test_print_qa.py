"""Synthetic publisher pages only. No network, frozen data or provider calls."""

import pytest

from decode_predict.print_qa import parse_print_qa, print_pairs, read_print_source


def parse(body, **kwargs):
    return parse_print_qa(
        f"<p>HOST: Outside?</p><article>{body}</article>",
        selector="article p",
        hosts=["Host", "Q", "A.V. Club"],
        **kwargs,
    )


def test_markup_breaks_and_repeated_answers():
    turns = parse("""
        <p>Introduction mentioning Ben Affleck.</p>
        <p><b>A.V. Club:</b> Is <i>this</i>
            yours?<br><strong>BEN&nbsp;AFFLECK</strong>: Yes.</p>
        <p>Q: Why &amp; when?</p><p>Affleck: Yes.</p>
        <p>Photo credit.</p>
    """)
    assert [(t.role, t.text, t.index) for t in turns] == [
        ("host", "Is this yours?", 1),
        ("subject", "Yes.", 2),
        ("host", "Why & when?", 3),
        ("subject", "Yes.", 4),
    ]
    assert turns[1].label == "BEN AFFLECK"


def test_roundtable_unknown_and_unlabelled_lines_block_pairing():
    turns = parse(
        """
        <p>HOST: Your view?</p><p>Casey Affleck: Go ahead.</p>
        <p>Ben Affleck: Fine.</p><p>Q: Are you sure?</p>
        <p>Unattributed comment</p><p>AFFLECK: Yes.</p>
    """,
        subjects=["Ben Affleck", "Affleck"],
    )
    assert [t.role for t in turns] == ["host", "other", "subject", "host", "subject"]
    assert turns[1].label == "Casey Affleck"
    assert turns[-1].index == 5


def test_aliases_are_explicit_and_exact():
    page = "<p>Q: A comment?</p><p>A: Yes.</p>"
    with pytest.raises(ValueError, match="subject"):
        parse(page)
    turns = parse(page, subjects=["A"])
    assert turns[1].role == "subject"
    with pytest.raises(ValueError, match="overlap"):
        parse(page, subjects=[" q "])


@pytest.mark.parametrize(
    "body",
    [
        "<p>HOST: Really? AFFLECK: Yes.</p><p>AFFLECK: Later.</p>",
        "<p>Q: Really?<b>Affleck:</b> Yes.</p><p>AFFLECK: Later.</p>",
        "<p>Q: Really?</p><p>AFFLECK: Yes. Matt Damon: No.</p>",
        "<p>Q: Really?</p><p>AFFLECK:</p><p>Yes.</p>",
    ],
)
def test_ambiguous_boundaries_require_review(body):
    with pytest.raises(ValueError, match="boundary"):
        parse(body)


def test_no_speaker_inference_from_formatting_or_mention():
    with pytest.raises(ValueError, match="host"):
        parse("<p><b>Ben Affleck, hello?</b></p><p>AFFLECK: Hello.</p>")
    with pytest.raises(ValueError, match="subject"):
        parse("<p>Q: What about Ben Affleck?</p><p>CASEY AFFLECK: Hello.</p>")


def test_decoded_source_offsets():
    turns = parse(
        "<p>Intro</p><p> Q: Go?<br><br> <b>AFFLECK:</b>   Hi &amp;\nbye.  </p>"
    )
    answer = turns[-1]
    assert (answer.index, answer.block, answer.line) == (2, 1, 2)
    raw = " AFFLECK:   Hi &\nbye.  "
    assert raw[answer.start : answer.end] == "Hi &\nbye."
    assert answer.text == "Hi & bye."


def test_local_train_pair_contract():
    turns = parse("""
        <p>Q: Go?</p><p>Affleck: Yes.</p><p>Matt: Yes.</p>
        <p>Affleck: Yes.</p><p>Host: More.</p><p>AFFLECK: No.</p>
        <p>Q: New?</p><p>Missing label</p><p>Affleck: Maybe.</p>
    """)

    def pair(reviewed=None):
        return print_pairs(
            turns, episode_id="print-a", date="2010-01-02", reviewed=reviewed
        )

    rows = pair()
    assert rows[0] == {
        "episode_id": "print-a",
        "date": "2010-01-02",
        "turn_id": 0,
        "question_id": "print-a:q:0",
        "question": "Go?",
        "text": "Yes.",
        "host_index": 0,
        "answer_index": 1,
        "status": "direct",
        "attribution_method": "publisher_label",
    }
    assert [r["turn_id"] for r in rows] == [0, 1, 2, 3]
    assert rows[2]["status"] == "statement"
    for row in rows[1::2]:
        assert row["question_id"] is row["question"] is row["host_index"] is None
    reviewed = pair({3: 0})[1]
    assert reviewed["question_id"] == rows[0]["question_id"]
    assert reviewed["status"] == "reviewed"
    for bad in ({3: 2}, {3: 4}, {4: 0}):
        with pytest.raises(ValueError):
            pair(bad)


@pytest.mark.parametrize("suffix", ["html", "pdf"])
def test_registry_and_cutoff_checked_before_source_access(tmp_path, suffix):
    from datetime import date
    from hashlib import sha256

    data = b"synthetic"
    row = {
        "id": "print-demo",
        "date": "2019-12-31",
        "format": "print_qa",
        "attribution_method": "publisher_label",
        "url": f"https://example.org/a.{suffix}",
        "sha256": sha256(data).hexdigest(),
    }

    def read(record):
        return read_print_source(
            tmp_path, record, approved={"print-demo"}, cutoff=date(2020, 1, 1)
        )

    for change in (
        {"id": "print-unapproved"},
        {"date": "2020-01-01"},
        {"date": "2021-03-01"},
        {"attribution_method": "caption_excerpt"},
        {"sha256": ""},
    ):
        with pytest.raises(ValueError, match="approved"):
            read(row | change)
    path = tmp_path / f"print-demo.{suffix}"
    path.write_bytes(data)
    assert read(row) == data
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes changed"):
        read(row)
