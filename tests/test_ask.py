import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from decode_predict import ask
from decode_predict.transform import model


def test_registration():
    state = ask.load_state()
    digest = run_path("reports/prereg/refit.py")["digest"]
    cells = pd.DataFrame(state["cells"])
    kernel, _ = ask._kernel(cells, cells, walk=False)
    expected = json.loads(Path("reports/prereg/train-fit.json").read_text())["M1"][
        "state"
    ]
    assert expected == dict(
        cells=len(cells),
        kernel=digest(kernel.tolist()),
        **{k: digest(state[k]) for k in ["mass", "outcomes", "alpha", "system"]},
    )
    for i, row in cells.iterrows():
        effects, n = ask.explain(state, row.parent, row.leaf, row.occasion)
        assert n >= 1
        assert sum(x for _, x, _ in effects) == pytest.approx(
            kernel[i] @ np.array(state["alpha"])
        )


ARGS = [
    "--question",
    "Larry King asks Ben Affleck about casting",
    "--occasion",
    "press_tour",
]


def test_manual(capsys, monkeypatch):
    monkeypatch.setattr(
        ask, "code_topic", lambda *_: pytest.fail("unexpected provider")
    )
    ask.main(ARGS + ["--topic", "E01", "--date", "2026-01-01"])
    assert "Calibrated P3 0.188753" in capsys.readouterr().out
    ask.main(ARGS + ["--topic", "E01", "--raw"])
    assert "Registered P3 0.211120" in capsys.readouterr().out
    ask.main(ARGS + ["--topic", "N02"])
    assert "thin data" in capsys.readouterr().out
    ask.main(ARGS + ["--topic", "P01.105"])
    result = capsys.readouterr().out
    assert "thin data" in result and "n=0" in result
    for extra in [["--topic", "BAD"], ["--date", "2000-01-01"]]:
        with pytest.raises(SystemExit):
            ask.main(ARGS + extra)


def test_blind(monkeypatch, capsys):
    calls = []

    def fake(root, engine, prompt, fields, system):
        calls.append(engine)
        assert "most specific code" in system
        assert "press_tour" not in prompt
        assert "Affleck" not in prompt and "King" not in prompt
        assert "casting" in json.loads(prompt)["host_question"]
        return {"topic_code": "E02.5", "parent_code": "E02", "confidence": "high"}

    monkeypatch.setattr(model, "ask", fake)
    ask.main(ARGS)
    assert calls == ["claude-opus-5-5"]
    assert "Topic E02.5" in capsys.readouterr().out


P11 = ARGS + ["--model", "p11", "--topic", "E02.1"]


def test_manual_p11_changes_only_framed_probability(monkeypatch, capsys):
    monkeypatch.setattr(
        model, "ask", lambda *_a, **_kw: pytest.fail("unexpected provider")
    )
    for invitation, expected in (("positive", "0.212670"), ("negative", "0.363682")):
        ask.main(
            P11 + ["--invites", invitation, "--tone", "neutral", "--qtype", "opinion"]
        )
        output = capsys.readouterr().out
        assert "Calibrated P3 0.206255" in output and "Uniform 0.333333" in output
        assert f"P11 exploratory, TRAIN only, not confirmed {expected}" in output
    with pytest.raises(SystemExit):
        ask.main(ARGS + ["--tone", "warm"])
    with pytest.raises(SystemExit):
        ask.main(P11 + ["--invites", "bad"])


def test_opus_framing_one_blind_call_and_override(monkeypatch, capsys):
    calls = []

    def fake(root, engine, prompt, fields, system):
        calls.append(engine)
        assert set(fields) == {"invites", "tone", "qtype"}
        assert all(
            k not in prompt
            for k in ["King", "Affleck", "press_tour", "E02.1", "2026", "hostile"]
        )
        assert "casting" in json.loads(prompt)["host_question"]
        return {"invites": "negative", "tone": "neutral", "qtype": "opinion"}

    monkeypatch.setattr(model, "ask", fake)
    ask.main(P11)
    assert "0.363682" in capsys.readouterr().out
    ask.main(P11 + ["--tone", "hostile", "--date", "2026-12-12"])
    result = capsys.readouterr().out
    assert "tone=hostile (manual)" in result and "invites=negative (Opus)" in result
    assert calls == ["claude-opus-5-5"] * 2


def test_p11_state_pin(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    monkeypatch.setattr(ask, "P11_STATE", bad)
    with pytest.raises(ValueError, match="state changed"):
        ask.main(P11 + ["--tone", "neutral", "--qtype", "fact", "--invites", "neutral"])


def test_raw_p11_and_calibration_guard(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    monkeypatch.setattr(ask, "PLATT", bad)
    monkeypatch.setattr(
        model, "ask", lambda *_a, **_kw: pytest.fail("unexpected provider")
    )
    with pytest.raises(ValueError, match="Platt"):
        ask.main(ARGS)
    ask.main(
        P11
        + ["--raw", "--invites", "negative", "--tone", "neutral", "--qtype", "opinion"]
    )
    line = capsys.readouterr().out
    assert "Registered P3 0.231887" in line
    assert "P11 exploratory, TRAIN only, not confirmed 0.363682" in line
