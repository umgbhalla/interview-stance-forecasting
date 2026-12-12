import pytest

from decode_predict.broadcast_context import context
from decode_predict.broadcast_train import (
    FRESH,
    KING,
    build,
    coalesce,
    html_turns,
    reviewed,
)


def test_registry_mismatch_stops_before_inventory(tmp_path):
    file = tmp_path / "fake"
    file.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Registry changed"):
        build(file, raw=tmp_path, out=tmp_path)


def test_mixed_cnn_line_and_continuations():
    line = "KING: Why?     B. AFFLECK: Because."
    html = f'<p class="cnnBodyText">{line}<br>More.<br>C. AFFLECK: Hello.</p>'
    spans = list(html_turns(KING, html.encode()))
    assert [line[s["start"] : s["end"]] for s in spans[:2]] == ["Why?", "Because."]
    turns = coalesce(spans)
    rows = list(
        reviewed(
            {"id": KING, "date": "2007-11-02", "attribution_method": "publisher_label"},
            turns,
        )
    )
    assert [(r["question"], r["text"]) for r in rows] == [("Why?", "Because. More.")]
    assert turns[1]["parts"] == [1, 2]


def test_fresh_air_excludes_movie_and_keeps_interview():
    turns = [
        {"source": FRESH, "unit": i, "speaker": s, "text": t}
        for i, s, t in [
            (6, "BEN AFFLECK", "Dialogue."),
            (44, "GROSS", "When?"),
            (45, "AFFLECK", "Today."),
            (80, "AFFLECK", "Dialogue."),
        ]
    ]
    rows = list(
        reviewed(
            {
                "id": FRESH,
                "date": "2013-01-15",
                "attribution_method": "publisher_label",
            },
            turns,
        )
    )
    assert [r["text"] for r in rows] == ["Today."]


def test_context_press_window_and_trigger():
    def row(key, dt):
        return context({"id": key, "date": dt, "url": "https://example.org"})

    assert row(KING, "2007-11-02")["days_to_release"] == -14
    assert row("broadcast-CNN-30839", "2001-05-21")["days_to_release"] == 4
    assert row("broadcast-CNN-214766", "2013-09-16")["days_since_trigger"] == 25
    with pytest.raises(ValueError, match="release window"):
        row(KING, "2007-12-30")
