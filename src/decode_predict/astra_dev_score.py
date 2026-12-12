"""Blind independent Astra DEV-only comparison with the frozen adjudicated proxy."""

import json

from .brief_score import gate
from .gold_dev import checked, dev_inputs
from .transform.combo import ROOT, reference
from .turn_score import score

MATCH = {
    0: 32,
    1: 21,
    2: 0,
    4: 22,
    7: 1,
    11: 2,
    12: 3,
    13: 23,
    14: 4,
    15: 5,
    16: 24,
    17: 7,
    18: 8,
    19: 37,
    20: 9,
    21: 25,
    22: 10,
    23: 11,
    24: 26,
    25: 12,
    26: 27,
    27: 13,
    28: 28,
    29: 14,
    30: 39,
    31: 16,
    32: 17,
    33: 18,
    35: 29,
    37: 30,
    40: 19,
    41: 20,
    42: 40,
}


def replay():
    rows, gold = dev_inputs()
    preds = json.loads(
        "".join(
            checked(
                ROOT / "astra_f.json",
                "e9648b48457f00a4ff5b92d58a0f67d89d9201747e0d093bc80fe5c45585828e",
            )
        )
    )
    result = score(rows, reference(rows, gold), preds, MATCH)
    for scope in ("in_turn", "full"):
        result[scope]["pass"] = gate(result[scope]["signs"])
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
