from decode_predict.transform import combo


def test_nested_duplicate_requires_agreeing_code_and_sign():
    a = {"sign": 1, "topic_code": "E01", "evidence_span": "Really good"}
    b = {**a, "evidence_span": "GOOD"}
    assert combo.duplicate(a, b)
    assert not combo.duplicate(a, {**b, "sign": -1})
    assert not combo.duplicate(a, {**b, "topic_code": "S01"})
    assert not combo.duplicate(a, {**b, "evidence_span": "great"})


def test_verify_and_recheck(monkeypatch):
    proposal = {"sign": 1, "value": 2}
    task = ("turn", "opus", proposal, proposal, "masked question and answer")
    yes = {"keep": True, "sign": 1, "reason": "favorable"}
    neg = {"keep": True, "sign": -1, "reason": "unfavorable"}
    drop = {"keep": False, "sign": 0, "reason": "reported voice"}
    for votes, status in [
        ([yes], "keep"),
        ([drop, drop], "drop"),
        ([drop, yes], "contested"),
        ([neg, yes], "contested"),
        ([neg, drop], "contested"),
        ([neg, neg], "correct"),
    ]:
        calls = []

        def fake(name, prompt, fields, votes=votes, calls=calls):
            calls.append((name, prompt))
            return votes[len(calls) - 1]

        monkeypatch.setattr(combo, "call", fake)
        result = combo.verify(task)
        assert result["status"] == status
        assert result["contested"] == (status == "contested")
        assert len(calls) == len(votes)
        assert calls[0][0] == combo.model.CHECK
        if len(votes) > 1:
            assert calls[1][0] == combo.OPUS and votes[0]["reason"] in calls[1][1]
        if status == "correct":
            assert result["final"] == {"sign": -1, "value": -2}
            assert result["proposal"] == proposal
