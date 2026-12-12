"""Reconstruct the frozen #5129 evaluation, never run an extractor."""

import json
from pathlib import Path

from .brief_score import gate
from .gold_dev import MANIFEST, checked, inputs
from .turn_score import score

ROOT = Path("runs/turn-test")
MATCH = {
    0: 0,
    3: 5,
    6: 9,
    7: 10,
    10: 14,
    11: 15,
    13: 16,
    14: 18,
    15: 17,
    17: 19,
    19: 20,
    20: 21,
    21: 22,
    23: 23,
    24: 24,
    25: 25,
    26: 27,
}


def replay():
    import csv

    rows, grades, manifest = inputs()
    if MANIFEST.read_text() != manifest:
        raise ValueError("split changed")
    ids = {
        r["source_id"]
        for r in csv.DictReader(manifest.splitlines())
        if r["split"] == "test"
    }
    turns = {r["source_id"]: r for r in rows if r["source_id"] in ids}
    if len(ids) != 50 or turns != json.loads(
        "".join(
            checked(
                ROOT / "blind.json",
                "44aa4a3e551cabfaa38f9d267f957b97c40962e576637b64dc66257cb3c9733c",
            )
        )
    ):
        raise ValueError("different blind inputs")
    preds = json.loads(
        "".join(
            checked(
                ROOT / "opus.json",
                "ba3b7d1421cd313799a4e646e9da833f6abb1151c6a434a81c281ecb90265821",
            )
        )
    )
    result = score(
        turns, [r for r in grades if r["source_id"] in ids and r["sign"]], preds, MATCH
    )
    for scope in ("in_turn", "full"):
        result[scope]["pass"] = gate(result[scope]["signs"])
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
