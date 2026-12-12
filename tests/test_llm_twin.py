import json
from types import SimpleNamespace

import pandas as pd
import pytest

from decode_predict.llm_twin import LLMTwin, probe_flags
from decode_predict.transform import model


@pytest.fixture
def records():
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=5),
            "topic": ["Ben on books"] * 4 + ["other"],
            "quote": [
                "Ben loves books by Matt",
                "unrelated",
                "same day",
                "future",
                "wrong topic",
            ],
            "split": "train",
        }
    )


def test_mask_rank_prior_cache_and_order(records, tmp_path, monkeypatch):
    calls = []

    def create(**request):
        assert request["model"] == "claude-sonnet-5-5"
        prompt = request["messages"][0]["content"]
        assert all(word not in prompt for word in ["Ben", "Matt", "Affleck", "secret"])
        payload = json.loads(prompt.splitlines()[-1])
        calls.append(payload)
        stance = "-2" if payload["quotes"] else "abstain"
        block = SimpleNamespace(type="text", text=json.dumps({"stance": stance}))
        return SimpleNamespace(stop_reason="end_turn", content=[block])

    monkeypatch.setattr(
        model,
        "client",
        lambda: SimpleNamespace(messages=SimpleNamespace(create=create)),
    )
    questions = pd.DataFrame(
        {
            "topic": ["new", "Ben on books", "Ben on books"],
            "date": ["2020-01-03"] * 3,
            "question": ["What?", "Affleck on books?", "Affleck on books?"],
            "gold_stance": "secret",
            "quote": "secret",
        },
        index=[9, 3, 1],
    )
    twin = LLMTwin(1, cache=tmp_path)
    twin.fit(records)
    assert twin.predict(questions) == [None, -2, -2]
    assert len(calls) == 2
    evidence = next(p for p in calls if p["quotes"])
    assert evidence["quotes"] == ["SPEAKER loves books by PERSON"]
    prior = LLMTwin(0, cache=tmp_path)
    prior.fit(records)
    assert prior.predict(questions) == [None] * 3
    assert calls[-1] == dict(evidence, quotes=[])
    assert len(calls) == 3
    monkeypatch.setattr(model, "client", lambda: pytest.fail("cache miss"))
    fresh = LLMTwin(1, cache=tmp_path)
    fresh.fit(records)
    assert fresh.predict(questions) == [None, -2, -2]


def test_strict_dates_and_refit(records, tmp_path, monkeypatch):
    twin = LLMTwin(cache=tmp_path)
    twin.fit(records)

    def check(cache, model, prompt, fields):
        assert json.loads(prompt.splitlines()[-1])["quotes"] == [
            "SPEAKER loves books by PERSON",
            "unrelated",
        ]
        return {"stance": "0"}

    monkeypatch.setattr("decode_predict.llm_twin.ask", check)
    assert twin.predict(records.iloc[[2]]) == [0]
    records.loc[2, "split"] = "held_out"
    with pytest.raises(ValueError):
        twin.fit(records)
    with pytest.raises(RuntimeError):
        twin.predict(records)


def test_probe():
    probe = pd.DataFrame(
        {"model": [model.BULK, model.CHECK], "topic": ["books"] * 2, "guess": [1, 0]}
    )
    q = pd.DataFrame({"topic": ["books"] * 2, "gold_stance": [0, 1]}, index=[4, 2])
    assert probe_flags(q, probe).to_dict() == {4: True, 2: False}
    with pytest.raises(ValueError):
        probe_flags(q, probe.iloc[:1])


def test_abstention_reasons(records, tmp_path, monkeypatch):
    twin = LLMTwin(cache=tmp_path)
    twin.fit(records)
    q = pd.DataFrame(
        {"topic": ["new", "Ben", "Ben on books", "invalid"], "date": "2021-01-01"}
    )

    def answer(cache, model, prompt, fields):
        return {"stance": "3" if "invalid" in prompt else "abstain"}

    monkeypatch.setattr("decode_predict.llm_twin.ask", answer)
    assert twin.predict(q) == [None] * 4
    assert [d["abstention_reason"] for d in twin.diagnostics] == [
        "empty_evidence",
        "masked_content",
        "model_abstain",
        "parse_failure",
    ]
    assert [d["quote_count"] for d in twin.diagnostics] == [0, 0, 4, 0]
    prior = LLMTwin(0, cache=tmp_path)
    prior.fit(records)
    assert prior.predict(q.iloc[:1]) == [None]
    assert prior.diagnostics[0]["abstention_reason"] == "model_abstain"


def test_usage_receipt(records, tmp_path, monkeypatch):
    msg = SimpleNamespace(
        model=model.CHECK,
        stop_reason="end_turn",
        usage=SimpleNamespace(
            model_dump=lambda mode: {"input_tokens": 10, "output_tokens": 3}
        ),
        content=[SimpleNamespace(type="text", text='{"stance":"1"}')],
    )
    monkeypatch.setattr(
        model,
        "client",
        lambda: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg)),
    )
    twin = LLMTwin(cache=tmp_path)
    twin.fit(records)
    assert twin.predict(records.iloc[:1]) == [1]
    key = twin.diagnostics[0]["prompt_hash"]
    usage = json.loads((tmp_path / "usage" / (key + ".json")).read_text())
    assert usage["input_tokens"] == 10 and usage["output_tokens"] == 3
