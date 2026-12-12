import json
import random

import numpy as np
import pandas as pd
import pytest

from decode_predict import item_links as il
from decode_predict.question_controls import mask_roles, scramble
from decode_predict.question_slices import target_slices

CFG = {"name": "Alex Reed", "aliases": ["Alex", "Reed"], "mask_names": "Smith"}


def test_roles_and_placebo():
    text = mask_roles("ALex, O’Neil or Smith?", CFG, ["Pat O'Neil"])
    assert text == "SPEAKER, HOST or PERSON?"
    assert scramble(text, "1") != scramble(text, "2")
    assert scramble("No names", "2") == "No names"
    assert scramble(text, "1") == scramble(text, "1")


def test_cluster_no_same_fold_or_other_topic():
    rows = pd.DataFrame(
        {
            "date": pd.date_range("2000-01-01", periods=14),
            "episode_id": range(14),
            "question_id": range(14),
            "target_vector": [[1, 0]] * 5 + [[0, 1], [0, 1], None] + [[1, 0]] * 6,
            "topic": ["A"] * 8 + ["B"] + ["A"] * 5,
        }
    )
    result = target_slices(rows)
    assert [result[i] for i in range(5, 10)] == [
        "unseen",
        "unseen",
        "unresolved",
        "unseen",
        "seen",
    ]


def test_anchor_scope_and_retrieval(monkeypatch):
    bank = il.read_csv("configs/item_anchors.csv")
    assert len(bank) == 10 and len(il.TOPICS) == 83
    assert all(i["topic_code"] in il.TOPICS for i in bank)
    assert all(
        not i["reference_distribution"]
        for i in bank
        if i["anchor_match"] == "same_item"
    )

    def encode(texts):
        assert len(texts) == 21 and texts[-1] == bank[-1]["framing_neg"]
        return np.array([[1.0, 0.0]] + [[0.0, 1.0]] * 19 + [[1.0, 0.0]])

    monkeypatch.setattr(il, "embed", encode)
    result = il.retrieve("proposition", bank)
    assert len(result) == 5 and result[0][0]["item_id"] == "tax"


def test_dual_verification_and_schema(monkeypatch):
    item = il.read_csv("configs/item_anchors.csv")[0]
    calls = []

    def ask(root, model, prompt, fields):
        if "match" not in fields:
            result = {
                k: v["enum"][0] if "enum" in v else False for k, v in fields.items()
            }
            return {
                **result,
                "target_text": "aid",
                "dimension": "amount",
                "proposition": "increase aid",
            }
        data = json.loads(prompt[len(il.VERIFY) :])
        calls.append(data["item"])
        return {
            "match": "SAME_ITEM",
            "orientation": "aligned"
            if data["item"] == item["framing_pos"]
            else "reversed",
            "span": "aid",
        }

    monkeypatch.setattr(il, "ask", ask)
    assert il.verify(None, "More aid?", item, random.Random(3)) == ("SAME_ITEM", 1)
    assert set(calls) == {item["framing_pos"], item["framing_neg"]}
    assert il.verify(None, "More?", item, random.Random(3)) == ("INVALID", 0)
    tags, _ = il.transform(None, "More aid?", "P19.1901")
    assert tags["q_target_type"] == "P" and tags["q_parent"] == "P19"
    assert set(tags) == {"q_target_type", "q_topic", "q_parent"}
    for code in ("S06", "N02", "X01", "other"):
        with pytest.raises(ValueError):
            il.transform(None, "More aid?", code)
    with pytest.raises(ValueError, match="Only masked"):
        il.link(None, {"answer": "leak"}, [], CFG, [])


def test_calibration_audit_and_prior_gate():
    def candidate(match="SAME_ITEM", anchor="same_item"):
        return il.Candidate("a", 0.91, match, 1, anchor)

    pilot = {i: [candidate()] for i in range(60)}
    gold = dict.fromkeys(pilot, ("a", 1))
    assert il.calibrate(pilot, gold) == (0.91, 0.91)
    assert il.wilson(30, 30) < 0.90
    for i in range(13):
        pilot[i] = [candidate("DISAGREE")]
    with pytest.raises(ValueError, match="No admissible"):
        il.calibrate(pilot, gold)
    assert il.decide([candidate("SAME_CONSTRUCT")], 0.92, 0.95)[0] == "review"
    accepted = dict.fromkeys(pilot, candidate())
    assert len(il.audit(accepted, 4)) == 6 and set(il.audit(accepted, 4).values()) == {
        0.1
    }
    accepted[0] = candidate(anchor="same_construct")
    assert len(il.population_links(accepted)) == 59


def test_stratified_draw():
    frame = pd.DataFrame(
        {
            "question_id": [str(i) for i in range(80)],
            "episode_id": ["a"] * 40 + ["b"] * 40,
            "attribution_method": "publisher_label",
            "ref_topic_leaf": "A03",
            "masked_question": "safe",
        }
    )
    for key in ["date", "ref_topic_parent", "ref_target_type", "ref_is_policy"]:
        frame[key] = "unused"
    sample = list(il.pilot_sample(frame, ["a", "b"]))
    assert len(sample) == 60 and all(p == 0.75 for r, p in sample)
    assert all("unused" not in r.values() for r, p in sample)
    with pytest.raises(ValueError):
        list(il.pilot_sample(frame, ["a"]))
    with pytest.raises(ValueError):
        list(il.pilot_sample(frame.assign(answer="leak"), ["a", "b"]))


def test_disagreement_is_routed_to_review(monkeypatch):
    item = il.read_csv("configs/item_anchors.csv")[0]
    matches = iter(["SAME_ITEM", "RELATED"])
    monkeypatch.setattr(
        il,
        "ask",
        lambda *args: {"span": "aid", "orientation": "aligned", "match": next(matches)},
    )
    assert il.verify(None, "More aid?", item, random.Random(1)) == ("DISAGREE", 0)
    with pytest.raises(ValueError, match="Non-TRAIN"):
        il.retrieve("aid", [{**item, "split_origin": "test"}])


def test_new_survey_match_is_independent_of_seed(monkeypatch):
    bank = il.read_csv("configs/item_anchors.csv")
    assert bank[0]["anchor_match"] == "same_construct"
    assert bank[1]["anchor_match"] == "same_item"
    monkeypatch.setattr(
        il, "transform", lambda *args: ({}, {"proposition": "foreign aid"})
    )
    monkeypatch.setattr(
        il,
        "retrieve",
        lambda *args: [
            (bank[0], 0.94),
            (bank[1], 0.84),
            ({**bank[0], "item_id": "local", "anchor_match": "bank"}, 0.75),
        ],
    )
    votes = iter([("SAME_ITEM", -1), ("SAME_CONSTRUCT", 1), ("SAME_ITEM", 1)])
    monkeypatch.setattr(il, "verify", lambda *args: next(votes))
    row = {
        "question_id": "q",
        "episode_id": "e",
        "masked_question": "Is foreign aid too high?",
        "topic_code": "P19.1901",
    }
    _, _, candidates = il.link(None, row, bank, CFG, [])
    assert [c.anchor_match for c in candidates] == [
        "same_item",
        "same_construct",
        "bank",
    ]
    exact, related, local = candidates
    assert il.decide([related], 0.90, 0.93) == ("review", None)
    result = il.population_links({"exact": exact, "related": related, "local": local})
    assert result.to_dict("records") == [
        {
            "question_id": "exact",
            "item_id": "aid",
            "anchor_match": "same_item",
            "polarity": -1,
        }
    ]
