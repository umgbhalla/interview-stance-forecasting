from decode_predict.panel import presence


def test_presence_counts_each_turn_once():
    turns = {k: {"answer_turn": "yes"} for k in "abcd"}
    preds = {k: {"stances": [1, 2] if k in "ab" else []} for k in turns}
    refs = [
        {"source_id": k, "evidence_span": "yes" if k == "a" else "outside"}
        for k in "aac"
    ]
    result = presence(turns, preds, refs)
    assert result["full"] == {
        "both": 1,
        "neither": 1,
        "candidate_only": 1,
        "reference_only": 1,
        "agreement": 0.5,
        "kappa": 0,
    }
    assert result["in_turn"]["reference_only"] == 0
    assert result["in_turn"]["kappa"] == 0.5


def test_empty_classes_are_undefined():
    result = presence({"a": {}}, {"a": {"stances": []}}, [])
    assert result["full"]["kappa"] is None
