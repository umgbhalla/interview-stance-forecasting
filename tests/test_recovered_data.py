import pytest

from decode_predict.appearances import appearances, unique_questions
from decode_predict.claims import claim_id, merge_spans, resolve
from decode_predict.gold_draw import draw
from decode_predict.transform.topic_review import bank, evidence


def test_appearance_merge_priority_and_guard():
    rows = [
        {"id": "a", "date": "2005-01-01", "source": "caption_excerpt"},
        {"id": "b", "date": "2005-01-03", "source": "publisher_label"},
    ]
    train = {"train": ["a", "b"], "held_out": []}
    shows = {"a": "Talk", "b": "Talk"}
    turns = [
        {
            "episode_id": k,
            "text": "Here is the interview with a speaker today",
            "question_id": k,
            "question": "Question",
        }
        for k in shows
    ]
    owner = appearances(rows, train, shows, turns)
    assert owner == {"a": "b", "b": "b"}
    assert unique_questions(turns + turns, owner) == [turns[1]]
    with pytest.raises(ValueError, match="Conflicting"):
        unique_questions(turns + [{**turns[1], "question": "Another"}], owner)
    assert appearances(rows, train, {**shows, "a": "Other"}, turns)["a"] == "a"
    with pytest.raises(ValueError, match="held-out candidate"):
        appearances(rows, {"train": ["a"], "held_out": ["b"]}, shows, turns[:1])


def test_blind_draw_excludes_whole_turn_and_question():
    turns = [
        {
            "episode_id": "ep",
            "turn_id": i,
            "question_id": f"ep:q:{i}",
            "source": "publisher_label",
            "date": "2005-01-03",
            "question": "Host",
            "text": "Answer",
            "status": "direct",
        }
        for i in range(7)
    ]
    turns.append({**turns[0], "turn_id": 7})
    blocked = {"ep:0:150", "ep:q:1"}
    owner = {"ep": "ep"}
    design, sheet = draw(turns, blocked, owner, "s", 3)
    assert (design, sheet) == draw(turns[::-1], blocked, owner, "s", 3)
    assert {r["question_id"] for r in design} == {f"ep:q:{i}" for i in range(2, 7)}
    assert all(r["probability"] == 0.6 for r in design)
    assert len(sheet) == 3 and not set(sheet[0]) & {"stance", "target", "topic", "sign"}


def test_claim_merge_is_transitive_within_claim_and_turn_only():
    a = claim_id("US courts", "trust", "stance5", 1)
    assert a == claim_id(" US  courts", "Trust", "stance5", 1)
    b = claim_id("US courts", "trust", "stance5", -1)
    assert a != b
    rows = [
        {
            "source_id": f"ep:4:{i}",
            "episode_id": "ep",
            "claim_id": k,
            "span_start": i,
            "span_end": i + 10,
        }
        for k, i in [(a, 0), (b, 1), (a, 7), (a, 13), (a, 23)]
    ]
    groups = merge_spans(rows, {"ep"})
    assert sorted(len(r["members"]) for r in groups) == [1, 1, 3]
    with pytest.raises(ValueError):
        merge_spans(rows, {"another"})


def test_review_low_confidence_and_adjudicate_disagreement_only():
    left = {
        "model": "one",
        "source_id": "q",
        "topic_code": "S01",
        "claim_id": "a",
        "sign": 1,
        "confidence": "high",
    }
    right = {**left, "model": "two"}
    assert resolve(left, right, pytest.fail) == left
    assert resolve(left, {**right, "confidence": "low"}, pytest.fail) is None
    other = {**right, "sign": 0}
    assert resolve(left, other, lambda key: {**left, "model": "three"})["sign"] == 1
    assert (
        resolve(left, other, lambda key: {**left, "sign": -1, "model": "three"}) is None
    )
    with pytest.raises(ValueError):
        resolve(left, left, pytest.fail)


def test_topic_pilot_closed_codes_and_blind_context():
    codes, book = bank()
    assert len(codes) == 83 and codes["E02.5"] == "E02" and "other" not in codes
    assert all(
        line.count(" / ") >= 2
        for line in book.splitlines()
        if line.startswith("|") and line[1] in "PAESXN"
    )
    cfg = {"name": "Lee", "aliases": [], "mask_names": "Smith"}
    turn = {"question": "Smith asks", "text": "Lee likes this", "topic": "hidden"}
    r = {
        "span_start": 4,
        "span_end": 14,
        "quote": "likes this",
        "topic": "hidden",
        "stance": 2,
    }
    data = evidence(r, turn, cfg)
    assert data == {
        "host": "PERSON asks",
        "before": "SPEAKER ",
        "marked": "likes this",
        "after": "",
    }
    with pytest.raises(ValueError):
        evidence({**r, "span_end": 8}, turn, cfg)


@pytest.mark.parametrize(
    "step", ["stance-gold", "topic", "host-question", "question-tags"]
)
def test_legacy_tuning_never_authorizes_new_batches(tmp_path, step):
    from decode_predict.transform.pilot import batches

    with pytest.raises(ValueError, match="independent gold"):
        batches(tmp_path / "ben-affleck", step, {"a": "input"}, pytest.fail, "hash")


def test_topic_overlay_does_not_flip_signs_or_leak_answers():
    import pandas as pd

    from decode_predict.reference_labels import EXCLUDE, overlay

    keys = [*EXCLUDE, "other:1:0", "other:2:0"]
    records = []
    topics = []
    turns = []
    for key in keys:
        ep, t, _ = key.split(":")
        records.append(
            {
                "source_id": key,
                "episode_id": ep,
                "date": "2000-01-01",
                "attribution_method": "publisher_label",
                "quote": "evidence",
                "span_start": 0,
                "span_end": 8,
                "stance": -2,
            }
        )
        code = "X01" if key == "other:2:0" else "E01"
        topics.append(
            {
                "source_id": key,
                "ref_topic_leaf": code,
                "ref_topic_parent": code,
                "target_changed": "yes",
            }
        )
        turns.append(
            {
                "episode_id": ep,
                "turn_id": int(t),
                "date": "2000-01-01",
                "source": "publisher_label",
                "question_id": "q",
                "text": "evidence",
            }
        )
    args = [pd.DataFrame(v) for v in [records, topics, turns]]
    result = overlay(
        *args, {"q"}, set(args[0].episode_id), {"X01": "X01", "E01": "E01"}
    )
    assert result.source_id.tolist() == keys[-2:]
    assert result.sign.tolist() == [-1, -1]
    assert result.eligible_r6.tolist() == [True, False]
    assert not {"quote", "text", "ref_topic_parent", "ref_topic_leaf"} & set(result)
    with pytest.raises(ValueError, match="Outside TRAIN"):
        overlay(*args, {"q"}, set(), {})
