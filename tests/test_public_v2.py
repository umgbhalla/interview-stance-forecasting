import json
from hashlib import sha256

import pytest

from decode_predict.public_v2 import check_csv, framing


@pytest.mark.parametrize(
    "raw",
    [
        b"a,a\nx,y\n",
        b"a,b\nx\n",
        b"a\nprivate text\n",
        b"a\n" + b"x" * 41,
        b'a\n"new\nline"\n',
    ],
)
def test_reject_invalid_csv(raw):
    with pytest.raises(ValueError):
        check_csv(raw)


def test_csv_limit():
    assert check_csv(b"question_id,vote_1\n" + b"x" * 40 + b",yes:-1\n") == 40


def test_framing():
    row = {
        "question_id": "q",
        "invites": "positive",
        "tone": "neutral",
        "qtype": "story",
        "source": "agree",
        "host_question": "excluded",
    }
    digest = sha256(
        json.dumps([row], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert list(framing([row], {"q"}, digest)) == [
        "question_id",
        "invites",
        "tone",
        "qtype",
        "source",
    ]
    for bad in [
        [],
        [row, row],
        [row | {"tone": "unrecognized"}],
        [row | {"invites": "negative"}],
    ]:
        with pytest.raises(ValueError):
            framing(bad, {"q"}, digest)
