import pytest

from decode_predict.panel_score import combine, decisions


def test_merge_two_spans():
    turns = {"a": {"answer_turn": "Nice. Really great."}}
    refs = {
        k: {"source_id": "a", "sign": 1, "evidence_span": k}
        for k in ("Nice.", "great.")
    }
    combine(turns, refs, "Nice.", "great.")
    assert len(refs) == 1
    assert refs["Nice."]["evidence_span"] == "Nice. Really great."


def test_all_vote_ids_must_match(monkeypatch):
    from decode_predict import panel_score

    monkeypatch.setattr(panel_score, "packet", lambda split: {"b7f97304613d56c0": {}})

    def row(key):
        return [
            "item_id,panel_real_stance,panel_sign,sonnet3\n",
            key + ",yes,tie,yes/0\n",
        ]

    monkeypatch.setattr(panel_score, "checked", lambda *args: row("wrong"))
    with pytest.raises(ValueError):
        decisions("dev", False, -1)
    k = "b7f97304613d56c0"
    monkeypatch.setattr(panel_score, "checked", lambda *args: row(k))
    with pytest.raises(ValueError):
        decisions("dev", False, None)
    assert decisions("dev", False, -1) == {k: -1}
    assert decisions("dev", False, 0) == {k: 0}
    assert decisions("dev", True, None) == {k: 0}
