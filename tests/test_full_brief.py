from pathlib import Path
from types import SimpleNamespace

from decode_predict.brief_score import gate
from decode_predict.transform import model
from decode_predict.transform.full_brief import INSTRUCTION, system_prompt


def test_revised_gate():
    signs = {
        "-1": {"precision": 0.90, "recall": 0.70},
        "1": {"precision": 0.85, "recall": 0.70},
        "0": {"precision": None, "recall": 0},
    }
    assert gate(signs)
    assert signs["0"]["pass"] is None
    signs["1"]["precision"] = 0.849
    assert not gate(signs)
    signs["1"]["precision"] = 1
    signs["-1"]["recall"] = 0.699
    assert not gate(signs)


def test_complete_brief_is_system_only(tmp_path, monkeypatch):
    brief = system_prompt()
    for name in ("qa_pairing_spec", "topic_bank"):
        assert Path(f"research/{name}.md").read_text() in brief
    assert INSTRUCTION in brief
    monkeypatch.setenv("DP_LLM_CACHE", str(tmp_path))
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="{}")]
        )

    monkeypatch.setattr(
        model,
        "client",
        lambda: SimpleNamespace(messages=SimpleNamespace(create=create)),
    )
    for system in (None, brief, brief, brief + "!"):
        model.ask(tmp_path, "test", "turn", {}, system=system)
    assert len(sent) == 3
    assert "system" not in sent[0]
    assert sent[1]["system"] == [
        {"type": "text", "text": brief, "cache_control": {"type": "ephemeral"}}
    ]
    assert sent[1]["messages"] == [{"role": "user", "content": "turn"}]
