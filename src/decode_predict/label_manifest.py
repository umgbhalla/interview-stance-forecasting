"""Prepare empty scale templates. This entry point never reads transcripts or calls a model."""

import json
from hashlib import sha256
from pathlib import Path

from .label_report import alpha
from .transform.turn import BANK

ROOT = Path("runs/label-scale")
SEED = "dp-labels-20261212-double-v1"
FIELDS = (
    "source_id",
    "episode_id",
    "attribution_method",
    "question_id",
    "date",
    "host_question",
    "answer_turn",
)


def layout(ids):
    """Sort primary IDs and draw an independent second pass across the whole frame."""
    ordered = sorted(ids)
    if len(set(ordered)) != len(ordered) or not all(ordered):
        raise ValueError("duplicate or missing source_id")

    def rank(k):
        return sha256(f"{SEED}|{k}".encode()).digest()

    second = sorted(ordered, key=rank)[: (15 * len(ordered) + 50) // 100]
    return {
        f"{role}/{i // 50 + 1:04d}/blind.json": group[i : i + 50]
        for role, group in [("primary", ordered), ("second", second)]
        for i in range(0, len(group), 50)
    }


def sign_alpha(pairs):
    """Reviewed, same-target and same-dimension pairs, before any adjudication."""
    pairs = list(pairs)
    if any(a not in (-1, 0, 1) or b not in (-1, 0, 1) for a, b in pairs):
        raise ValueError("invalid sign")
    overall = alpha(pairs)
    return {
        "pairs": len(pairs),
        "overall": overall,
        "pass": overall is not None and overall >= 0.67,
        "one_vs_rest": {
            str(s): alpha((a == s, b == s) for a, b in pairs) for s in (-1, 0, 1)
        },
    }


def obj(props):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(props),
        "properties": props,
    }


def schema(value):
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "minProperties": 1,
        "maxProperties": 50,
        "propertyNames": {"minLength": 1},
        "additionalProperties": value,
    }


def templates():
    text = {"type": "string", "minLength": 1}
    blind = obj(dict.fromkeys(FIELDS, text))
    blind["properties"]["date"] = {**text, "format": "date"}
    stance = obj(
        {
            "target": text,
            "claim": text,
            "topic_code": {"enum": list(BANK)},
            "sign": {"type": "integer", "enum": [-1, 0, 1]},
            "value": {"type": "integer", "minimum": -2, "maximum": 2},
            "evidence_span": text,
            "mode": {"const": "own"},
            "off_target": {"type": "boolean"},
        }
    )
    coded = obj(
        {
            "answer_relation": {"enum": ["reply", "partial", "dodge", "non_reply"]},
            "stances": {"type": "array", "items": stance},
        }
    )
    return {
        "blind.schema.json": schema(blind),
        "coded.schema.json": schema(coded),
        "manifest.template.json": {
            "state": "template_only",
            "split": "TRAIN",
            "frame_sha256": None,
            "batch_size": 50,
            "double_code_seed": SEED,
            "double_code_percent": 15,
            "confirmed_engines": [],
            "require_different_second_engine": True,
            "batches": [],
        },
        "batch.template.json": {
            "role": None,
            "engine": None,
            "coder_id": None,
            "blind_path": None,
            "blind_sha256": None,
            "source_ids": [],
            "output_sha256": None,
        },
        "blind.example.json": {
            "synthetic:1:0": {
                "source_id": "synthetic:1:0",
                "episode_id": "synthetic",
                "attribution_method": "publisher_label",
                "question_id": "synthetic:q:1",
                "date": "2000-01-01",
                "host_question": "How was the editing?",
                "answer_turn": "I liked the editing.",
            }
        },
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, data in templates().items():
        (ROOT / name).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
