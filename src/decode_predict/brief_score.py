"""Apply #5088 gates to DEV only, without altering the earlier reports."""

import json
from collections import Counter
from hashlib import sha256

from .combo_score import estimate
from .gold_dev import dev_inputs
from .transform.full_brief import DIR, read, reference
from .turn_score import score

# Raw proposal index -> reference index. For combined claims take the first
# matching dimension and give no further credit for that proposal.
MATCH = {
    1: 21,
    2: 2,
    4: 23,
    5: 4,
    6: 5,
    7: 7,
    8: 8,
    10: 9,
    12: 25,
    13: 10,
    14: 11,
    15: 26,
    16: 12,
    17: 13,
    18: 14,
    19: 39,
    20: 17,
    21: 18,
    23: 30,
    24: 31,
    25: 20,
}
GATES = {"-1": 0.90, "1": 0.85}


def gate(signs):
    for sign, m in signs.items():
        m["pass"] = (
            None
            if sign not in GATES
            else (m["precision"] or 0) >= GATES[sign] and (m["recall"] or 0) >= 0.70
        )
    return all(signs[s]["pass"] for s in GATES)


def replay():
    for file, digest in [
        ("extract", "e6196e5c522b0481a62fcf676cadd5d5f039340e1e4048325b6eccc4e9941b6d"),
        (
            "decisions",
            "3da40b4ab0b858fcf5d4b715bef0cee7802ed80e92392230777c5f3fd1927723",
        ),
    ]:
        if sha256((DIR / f"{file}.json").read_bytes()).hexdigest() != digest:
            raise ValueError("changed outputs")
    rows, gold = dev_inputs()
    refs = reference(rows, gold)
    log = read(DIR / "decisions.json")
    output = {}
    for stage in ("proposed", "accepted"):
        data = {k: {"stances": []} for k in rows}
        links = {}
        n = 0
        for i, r in enumerate(log):
            if stage == "accepted" and r["status"] not in ("keep", "correct"):
                continue
            data[r["source_id"]]["stances"].append(
                r["proposal" if stage == "proposed" else "final"]
            )
            if i in MATCH:
                links[n] = MATCH[i]
            n += 1
        metrics = score(rows, refs, data, links)
        for scope in ("in_turn", "full"):
            metrics[scope]["pass"] = gate(metrics[scope]["signs"])
        output[stage] = metrics
    output["decisions"] = Counter(r["status"] for r in log)
    output["price"] = estimate(log, False, DIR)
    return output


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
