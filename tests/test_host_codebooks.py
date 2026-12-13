import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

from decode_predict.framing import FIELDS

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "docs/codebooks" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_topic_hierarchy_and_framing():
    topics = rows("topics.csv")
    bank = {r["topic_code"]: r["parent_code"] for r in topics}
    assert len(topics) == len(bank) == 83
    assert len(set(bank.values())) == 44
    branches = {p for k, p in bank.items() if k != p}
    assert len(branches) == 11
    for r in topics:
        code, parent = r["topic_code"], r["parent_code"]
        assert bank[parent] == parent
        assert r["is_leaf"] == str(int(code not in branches))
        assert r["label"] and r["definition"]
    frame = rows("framing.csv")
    assert len(frame) == 10
    assert {(r["field"], r["value"]) for r in frame if r["definition"]} == {
        (field, value) for field, values in FIELDS.items() for value in values
    }


def test_train_kappas():
    stats = rows("kappas.csv")
    assert len(stats) == 5
    assert {r["field"] for r in stats} == {"parent_code", "topic_code", *FIELDS}
    for row in stats:
        assert (row["split"], row["stage"]) == ("train", "pre_resolution")
        n, m, c = (int(row[k]) for k in ("questions", "matches", "chance_numerator"))
        assert n == 347 and 0 <= m <= n and 0 <= c < n * n
        assert float(row["cohen_kappa"]) == (n * m - c) / (n * n - c)


def test_stancepoint_question_inventory():
    mapping = rows("stancepoint.csv")
    keys = sorted({r["question_url"] for r in mapping})
    assert len(keys) == len(mapping) == 25
    # Sorted unique question_url values from the Q2 release, LF terminated.
    assert sha256(("\n".join(keys) + "\n").encode()).hexdigest() == (
        "9e632453698813f981edd9b4d1b5234fc8dcd2885255ec9b0c801fdd459bb3d8"
    )
    assert Counter(r["relation"] for r in mapping) == {
        "broad": 8,
        "adjacent": 16,
        "unmapped": 1,
    }
    valid = {r["topic_code"] for r in rows("topics.csv")}
    for row in mapping:
        code = row["topic_code"]
        assert row["mapping_basis"]
        if row["relation"] == "unmapped":
            assert not code
        else:
            assert code in valid and not code.startswith(("N", "X"))
