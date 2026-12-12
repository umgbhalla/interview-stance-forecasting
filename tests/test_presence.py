import pytest

from decode_predict.presence import agreement, compare


def test_kappa_and_missing_panel():
    left = dict(enumerate([True] * 41 + [False] * 9))
    right = dict(enumerate([True] * 39 + [False] * 2 + [True] + [False] * 8))
    assert agreement(left, right)["kappa"] == pytest.approx(0.8051948052)
    assert agreement({1: False}, {1: False})["kappa"] is None
    with pytest.raises(ValueError):
        agreement(left, {1: False})


def test_votes_require_complete_alignment():
    coder = {"a": {"stances": [{}]}, "b": {"stances": []}}
    data = {key: coder for key in ["coderA_opus", "coderB_sonnet", "opus_v1"]}
    for i in range(1, 4):
        data[f"votes{i}"] = [
            {"source_id": "a", "stance_n": 1, "real_stance": "yes" if i < 3 else "no"}
        ]
    assert compare(data)["panel"] == "pending"
    data["panel"] = {"a": True, "b": False}
    result = compare(data)
    assert result["weak"] == 1
    assert result["pairs"]["v1 vs panel"]["kappa"] == 1
    data["votes1"] *= 2
    with pytest.raises(ValueError):
        compare(data)


def test_panel_projection_keeps_empty_passages():
    from decode_predict.presence import panel_presence

    blind = {key: {"host_question": key, "answer_turn": "reply"} for key in "ab"}
    items = [{"item_id": i, "question": "a", "passage": "reply"} for i in [1, 2]]
    votes = [
        {"item_id": 1, "panel_real_stance": "yes"},
        {"item_id": 2, "panel_real_stance": "no"},
    ]
    assert panel_presence(blind, items, votes) == {"a": True, "b": False}
    with pytest.raises(ValueError, match="coverage"):
        panel_presence(blind, items, votes[:1])
