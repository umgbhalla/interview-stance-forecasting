from types import SimpleNamespace

import pytest

from decode_predict.label_manifest import FIELDS, layout, sign_alpha, templates
from decode_predict.transform import batch_dev, model


def test_layout():
    ids = [f"p{i}" for i in range(2400)]
    groups = layout(ids)
    assert layout(reversed(ids)) == groups
    primary = [
        k for path, ks in groups.items() if path.startswith("primary/") for k in ks
    ]
    second = [
        k for path, ks in groups.items() if path.startswith("second/") for k in ks
    ]
    assert primary == sorted(ids)
    assert len(second) == len(set(second)) == 360 and set(second) <= set(ids)
    assert max(map(len, groups.values())) == 50
    with pytest.raises(ValueError):
        layout(["dup", "dup"])
    manifest = templates()
    assert not manifest["manifest.template.json"]["batches"]
    assert set(next(iter(manifest["blind.example.json"].values()))) == set(FIELDS)


def test_sign_alpha():
    assert sign_alpha([])["overall"] is None
    assert not sign_alpha([(1, 1)])["pass"]
    assert sign_alpha([(1, 1), (-1, -1), (0, 0)])["one_vs_rest"] == {
        "-1": 1,
        "0": 1,
        "1": 1,
    }
    assert not sign_alpha([(1, -1), (-1, 1)])["pass"]


def test_ten_unique_slots(monkeypatch):
    rows = {str(i): {} for i in range(10)}
    monkeypatch.setattr(batch_dev, "prepare", lambda cfg, row: ("{}", {}))
    slots = list(reversed(batch_dev.SLOTS))

    def ask(*args, **kwargs):
        assert kwargs["extended"]
        return {
            "turns": [
                {"slot": slot, "stances": [], "answer_relation": slot} for slot in slots
            ]
        }

    monkeypatch.setattr(model, "ask", ask)
    result = batch_dev.batch({}, rows, "brief")
    assert result["0"]["answer_relation"] == "turn_0"
    slots[-1] = slots[0]
    with pytest.raises(ValueError):
        batch_dev.batch({}, rows, "brief")


def test_streaming_budget_and_key(tmp_path, monkeypatch):
    from contextlib import contextmanager

    monkeypatch.setenv("DP_LLM_CACHE", str(tmp_path))
    calls = []

    @contextmanager
    def stream(**kwargs):
        calls.append(kwargs)
        msg = SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="{}")]
        )
        yield SimpleNamespace(get_final_message=lambda: msg)

    monkeypatch.setattr(
        model,
        "client",
        lambda: SimpleNamespace(messages=SimpleNamespace(stream=stream)),
    )
    args = ("model", "prompt", {})
    assert model.request_key(*args, extended=True) != model.request_key(*args)
    for _ in range(2):
        model.ask(tmp_path, *args, extended=True)
    assert len(calls) == 1
    assert calls[0]["thinking"] == {"type": "adaptive"}
    assert calls[0]["max_tokens"] == 32768
    assert calls[0]["output_config"]["effort"] == "high"
