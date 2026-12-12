import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from decode_predict import main
from decode_predict.content import ContentTwin
from decode_predict.score import scoreboard


def test_exact_transfer_and_training_cutoff():
    vectors = {"a": [9, 0], "b": [0, 2], "c": [4, 3], "d": [-5, 0], "e": [1, 1]}
    twin = ContentTwin(lambda texts: [vectors[t] for t in texts])
    train = pd.DataFrame(
        {
            "source_id": list("abcd"),
            "episode_id": list("abcd"),
            "question": list("abcd"),
            "stance": [1, -1, 1, 2],
            "date": ["2020-01-01", "2020-01-01", "2020-02-01", "2020-03-01"],
            "split": "train",
            "nearest_source_id": "d",
        }
    )
    twin.fit(train)
    assert twin.history.nearest_source_id.tolist() == ["a", "b"]
    assert twin.threshold == 0.8
    q = pd.DataFrame({"question": list("ebad"), "gold_stance": -2}, index=[2, 1, 1, 4])
    assert twin.link(q).nearest_source_id.tolist() == list("cbad")
    assert twin.predict(q) == [1, -1, 1, 2]
    assert twin.predict(q.assign(gold_stance=2)) == [1, -1, 1, 2]
    vectors["f"] = [-1, -1]
    assert twin.predict(pd.DataFrame({"question": ["f"]})) == [None]
    assert twin.predict(q.iloc[:0]) == []
    for invalid in (train.iloc[::-1], train.assign(split="test"), train.iloc[:2]):
        with pytest.raises(ValueError):
            twin.fit(invalid)
        with pytest.raises(RuntimeError):
            twin.predict(q)


def test_scorecard():
    q = pd.DataFrame(
        {
            "question_id": list("abcd"),
            "topic": list("xxyy"),
            "gold_stance": [1, 1, -1, -1],
            "covered": [True, True, False, False],
            "leaked": [False, False, True, True],
        }
    )
    answers = {"a": [1, None, 1, -1], "b": [None] * 4}
    rows = scoreboard(q, answers)
    assert rows == scoreboard(q, answers)
    a = {r["group"]: r for r in rows if r["twin"] == "a"}
    assert a["all"]["accuracy"] == 0.5
    assert a["all"]["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert a["all"]["abstentions"] == 1
    assert a["covered/leaked"]["accuracy_ci"] is None
    assert a["uncovered"]["n"] == a["leaked"]["n"] == 2
    assert rows[1]["macro_f1_ci"] == [0, 0]
    with pytest.raises(ValueError):
        scoreboard(q, {"a": [0]})
    with pytest.raises(ValueError):
        scoreboard(q.assign(leaked=None), answers)


def test_report(tmp_path, monkeypatch):
    def fake_embed(texts):
        return [[len(t), 1] for t in texts]

    monkeypatch.setattr(
        "decode_predict.report.ContentTwin", lambda: ContentTwin(fake_embed)
    )
    result = CliRunner().invoke(main, ["report", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.exception
    card = json.loads((tmp_path / "scorecard.json").read_text())
    assert card["synthetic"] and card["draws"] == 1000
    assert len([r for r in card["rows"] if r["group"] == "all"]) == 5
    for name in ["twins", "coverage", "calibration", "topics"]:
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_paired_differences_preserve_abstentions():
    q = pd.DataFrame(
        {
            "question_id": list("abcd"),
            "topic": "x",
            "gold_stance": [1, 1, 0, 0],
            "covered": True,
            "leaked": False,
        }
    )
    rows = scoreboard(
        q, {"copy": [1] * 4, "abstain": [1, 1, None, None], "majority": [1] * 4}
    )
    indexed = {(r["group"], r["twin"]): r for r in rows}
    for metric in ("accuracy", "macro_f1"):
        assert indexed["all", "copy"][metric + "_delta_ci"] == [0, 0]
        assert indexed["leaked", "copy"][metric + "_delta_ci"] is None
    a = indexed["all", "abstain"]
    assert a["accuracy_delta_ci"] == [0, 0]
    assert a["macro_f1_delta"] == pytest.approx(0.5 - 1 / 3)
    assert a["abstentions"] == 2


def test_paired_scores_without_probe_preserve_topic_and_coverage_groups():
    q = pd.DataFrame(
        {
            "question_id": ["a", "b", "c"],
            "topic": ["books", "books", "music"],
            "gold_stance": [1, -1, 0],
            "covered": [True, True, False],
        }
    )
    rows = scoreboard(q, {"majority": [1, 1, 1], "content": [1, -1, None]})
    content = {r["group"]: r for r in rows if r["twin"] == "content"}
    assert set(content) == {"all", "covered", "uncovered", "topic/books", "topic/music"}
    assert content["topic/books"]["accuracy_delta"] == 0.5
    assert (
        content["covered"]["macro_f1_delta_ci"]
        == content["topic/books"]["macro_f1_delta_ci"]
    )
    assert content["uncovered"]["abstentions"] == 1
    assert content["topic/music"]["accuracy_delta_ci"] == [0, 0]
