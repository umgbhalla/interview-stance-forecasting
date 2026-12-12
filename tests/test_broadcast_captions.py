import pytest

from decode_predict.broadcast_captions import parse_vtt


def test_explicit_labels_offsets_and_cue_boundaries():
    vtt = (
        "WEBVTT\r\n\r\nfirst\r\n00:00:01.000 --> 00:00:03.000 align:start\r\n"
        ">> Jimmy Fallon: Why?\r\n>> BEN AFFLECK: Yes,\r\nindeed.\r\n\r\n"
        "00:03.000 --> 00:04.000\r\n>> More.\r\n\r\n"
    )
    turns = list(parse_vtt(vtt, "clip", "Jimmy Fallon"))
    assert [t["speaker"] for t in turns] == ["Jimmy Fallon", "Ben Affleck", ""]
    assert [t["unit"] for t in turns] == [0, 0, 1]
    assert [t["text"] for t in turns] == ["Why?", "Yes,\r\nindeed.", "More."]
    assert all(vtt[t["start"] : t["end"]] == t["text"] for t in turns)
    assert all(t["source"] == "clip" for t in turns)


def test_unknown_guest_makes_cue_ambiguous_and_no_inference():
    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n"
        ">> Ben Affleck: Hello. >> Casey Affleck: Hi.\n\n"
        "00:00:02.000 --> 00:00:03.000\n"
        ">> Jimmy: Question? >> Ben: Answer.\n\n"
        "00:00:03.000 --> 00:00:04.000\nUnmarked words.\n"
    )
    turns = list(parse_vtt(vtt, "clip", "Jimmy Fallon"))
    assert [t["speaker"] for t in turns] == [""] * 5
    assert all(vtt[t["start"] : t["end"]] == t["text"] for t in turns)


def test_invalid_host():
    for host in ("", "BEN AFFLECK"):
        with pytest.raises(ValueError):
            list(parse_vtt("WEBVTT\n", "clip", host))


def test_metadata_is_not_a_cue_and_unicode_offsets_are_original():
    vtt = (
        "WEBVTT\n\nNOTE sample\n00:00:01.000 --> 00:00:02.000\n"
        ">> Ben Affleck: Not a cue.\n\n"
        "00:00:02.000 --> 00:00:03.000\n"
        "Unlabelled. >> Ben Affleck: Café &amp; tea.\n"
    )
    turns = list(parse_vtt(vtt, "clip", "Jimmy Fallon"))
    assert [(t["speaker"], t["text"]) for t in turns] == [
        ("", "Unlabelled."),
        ("Ben Affleck", "Café &amp; tea."),
    ]
    assert all(vtt[t["start"] : t["end"]] == t["text"] for t in turns)


def test_escaped_marker_preserves_offsets():
    raw = "00:00:00.000 --> 00:00:01.000\n&gt;&gt; BEN AFFLECK: Hello."
    (t,) = parse_vtt(raw, "v", "Jimmy")
    assert t["speaker"] == "Ben Affleck"
    assert raw[t["start"] : t["end"]] == "Hello."


def test_feed_mentions_are_not_direct_addresses():
    from decode_predict.broadcast_captions import feed_coverage

    payload = {
        "speakers": [{}, {}],
        "segments": [
            {"speaker": 0, "words": [{"text": "Have you seen Ben Affleck?"}]},
            {"speaker": 1, "words": [{"text": "Ben, what did you think?"}]},
            {"speaker": 0, "words": [{"text": "Hello."}]},
        ],
    }
    assert feed_coverage(payload) == (3, [(1, 2)])
    payload["segments"][2]["speaker"] = 2
    with pytest.raises(ValueError, match="speaker"):
        feed_coverage(payload)
