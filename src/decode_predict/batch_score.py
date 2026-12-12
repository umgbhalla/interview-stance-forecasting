"""Compare the single adaptive-thinking DEV run with the blind agent."""

import json
from hashlib import sha256

from .brief_score import gate
from .combo_score import C_MATCH, priced
from .gold_dev import dev_inputs
from .transform.batch_dev import DIR
from .transform.combo import CACHE, OPUS, ROOT, read, reference
from .turn_score import score

DIGEST = "34c386ff30cf3a2f9373648072e3e60dad55b7c0e7381f8de0017de7395e44e3"
# One reviewed target and dimension per proposal before the span overlap test.
MATCH = {
    1: 21,
    2: 2,
    4: 23,
    5: 5,
    6: 4,
    7: 36,
    8: 7,
    9: 8,
    10: 37,
    11: 9,
    12: 25,
    13: 38,
    14: 10,
    15: 11,
    16: 13,
    17: 39,
    18: 17,
    19: 18,
    20: 20,
}


def counts(result):
    matrix = result["in_turn"]["matrix"]
    return {
        "predictions": [sum(r[i] for r in matrix) for i in range(3)],
        "correct": [matrix[i][i] for i in range(3)],
    }


def compare(candidate, baseline):
    a, b = counts(candidate), counts(baseline)
    delta = {k: [x - y for x, y in zip(a[k], b[k], strict=True)] for k in a}
    return {
        "c": b,
        "d_prime": a,
        "difference": delta,
        "within_two": {k: all(abs(n) <= 2 for n in v) for k, v in delta.items()},
    }


def replay():
    rows, gold = dev_inputs()
    refs = reference(rows, gold)
    baseline = score(rows, refs, read(ROOT / "opus.json"), C_MATCH)
    path = DIR / "extract.json"
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("changed batch outputs")
    data = read(path)
    candidate = score(rows, refs, data, MATCH)
    for scope in ("in_turn", "full"):
        candidate[scope]["pass"] = gate(candidate[scope]["signs"])
    keys = list(dict.fromkeys(r["request_key"] for r in data.values()))
    if len(keys) != 5:
        raise ValueError("expected five request keys")
    receipts = [read(CACHE / "transforms/usage" / f"{key}.json") for key in keys]
    if not all(
        r["effort"] == "high"
        and r["thinking_mode"] == "adaptive"
        and r["max_tokens"] == 32768
        for r in receipts
    ):
        raise ValueError("wrong thinking configuration")
    usage = priced(keys, OPUS)
    usage["thinking_tokens_by_batch"] = [
        r["output_tokens_details"]["thinking_tokens"] for r in receipts
    ]
    return {
        "d_prime": candidate,
        "comparison": compare(candidate, baseline),
        "usage": usage,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
