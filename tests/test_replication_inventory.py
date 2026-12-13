import pytest

from decode_predict.replication_inventory import inventory, media_pairs


def interview(*turns):
    return list(
        media_pairs(
            {
                "program": "CNN Larry King Live",
                "speaker": [label for label, _ in turns],
                "utt": [text for _, text in turns],
            }
        )
    )


def test_conservative_pair_screen():
    pairs = interview(
        ("ANGELINA JOLIE, ACTOR", "Hello"),
        ("KING", "Was it fun?"),
        ("JOLIE", "Yes"),
        ("OTHER", "Really?"),
        ("JOLIE", "Yes"),
    )
    assert pairs == [("Angelina Jolie", "Was it fun?", "Yes")]
    assert not interview(("KING", "Ready?"), ("DAMON", "Yes"))
    assert not interview(
        ("MATT DAMON", "Hi"), ("ARWA DAMON", "Hi"), ("KING", "Ready?"), ("DAMON", "Yes")
    )
    assert not interview(("JOHN KING", "Hi"), ("KING", "Ready?"), ("MATT DAMON", "Yes"))
    assert not interview(("KING", "Ready?"), ("OTHER", "Wait"), ("MATT DAMON", "Yes"))


def test_skip_replay_until_end_marker():
    pairs = interview(
        ("ANNOUNCER", "(BEGIN VIDEO CLIP)"),
        ("KING", "Ready?"),
        ("BILL MAHER", "Yes"),
        ("ANNOUNCER", "(END VIDEO CLIP)"),
        ("KING", "Now?"),
        ("MAHER", "Maybe"),
    )
    assert pairs == [("Bill Maher", "Now?", "Maybe")]
    with pytest.raises(ValueError, match="Unaligned"):
        list(media_pairs({"speaker": ["KING"], "utt": []}))


def test_count_first_air_date_per_guest_and_pair():
    rows = [
        ("A", "2011-01-01", "Ready?", "Yes!"),
        ("A", "2010-1-3", "READY?", "yes"),
        ("A", "2010-01-03", "Again?", "Yes"),
        ("A", "2010-01-04", "Finished?", "No"),
        ("A", "2010-2-30", "Invalid?", "Yes"),
        ("A", None, "No date?", "Yes"),
        ("A", "2011-01-01", "Ready.", "Yes"),
        ("A", "2011-01-01", "Empty?", "..."),
        ("B", "2011-01-01", "Ready?", "Yes"),
    ]
    expected = [("A", 2010, 2, 3, 2), ("B", 2011, 1, 1, 1)]
    assert list(inventory(rows)) == list(inventory(reversed(rows))) == expected


def test_reject_changed_source_before_printing(tmp_path, monkeypatch, capsys):
    from decode_predict import replication_inventory as r3

    (tmp_path / "train.json").write_bytes(b"")
    monkeypatch.setattr("sys.argv", ["inventory", str(tmp_path)])
    with pytest.raises(ValueError, match="MediaSum checksum mismatch"):
        r3.main()
    assert not capsys.readouterr().out


def test_fed_does_not_count_combined_test_twice(monkeypatch):
    from hashlib import sha256
    from io import BytesIO

    from decode_predict import replication_inventory as r3

    data = b'{"chair_name":"Chair","meeting_date":"2019-01-01","reporter_name":"R","reporter_org":"O","question_text":"OK?","answer_text":"Yes"}\n'
    assert set(r3.FED_HASHES) == {"train", "dev", "test"}
    monkeypatch.setattr(r3, "FED_HASHES", {"test": sha256(data).hexdigest()})
    monkeypatch.setattr(r3, "urlopen", lambda url, timeout: BytesIO(data))
    assert list(r3.inventory(r3.fed())) == [("Chair", 2019, 1, 1, 1)]
