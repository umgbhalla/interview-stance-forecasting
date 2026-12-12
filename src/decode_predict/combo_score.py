"""Offline DEV replay and standalone list-price estimates from provider receipts."""

import json
from collections import Counter
from hashlib import sha256

from .gold_dev import dev_inputs
from .transform.combo import CACHE, DIR, OPUS, ROOT, model, read, reference
from .turn_score import REVIEW, score


def priced(keys, name):
    totals = Counter()
    for key in keys:
        r = read(CACHE / "transforms/usage" / f"{key}.json")
        if (
            r["model"] != name
            or r["stop_reason"] != "end_turn"
            or r["cache_creation_input_tokens"]
            != (r.get("cache_creation") or {}).get("ephemeral_5m_input_tokens", 0)
        ):
            raise ValueError("unexpected receipt or cached tokens")
        if r["cache_creation_input_tokens"] or r["cache_read_input_tokens"]:
            totals.update(
                writes_5m=r["cache_creation_input_tokens"],
                reads=r["cache_read_input_tokens"],
            )
        totals.update(calls=1, input=r["input_tokens"], output=r["output_tokens"])
    rate = {OPUS: 4, model.CHECK: 2}[name]
    return {
        **totals,
        "usd": rate
        * (
            totals["input"]
            + 5 * totals["output"]
            + 1.25 * totals["writes_5m"]
            + 0.05 * totals["reads"]
        )
        / 1e6,
    }


def estimate(decisions, union, directory=DIR):
    stages = {
        "extract_opus": priced(
            [r["request_key"] for r in read(directory / "extract.json").values()], OPUS
        )
    }
    if union:
        stages["extract_sonnet"] = priced(
            [r["request_key"] for r in read(ROOT / "sonnet.json").values()], model.CHECK
        )
    stages["verify"] = priced([r["verify"]["key"] for r in decisions], model.CHECK)
    stages["recheck"] = priced(
        [r["second"]["key"] for r in decisions if r["second"]], OPUS
    )
    cost = sum(r["usd"] for r in stages.values())
    return {
        "stages": stages,
        "usd_100": round(cost * 2, 6),
        "usd_2400": round(cost * 48, 6),
    }


# Indices in the frozen decision log -> reviewed reference indices.
MATCH = {
    1: 21,
    2: 2,
    4: 5,
    5: 4,
    7: 7,
    8: 8,
    10: 9,
    12: 38,
    13: 10,
    14: 25,
    17: 26,
    18: 11,
    19: 28,
    20: 13,
    23: 17,
    24: 18,
    26: 20,
}
C_MATCH = {
    1: 0,
    3: 1,
    4: 2,
    5: 3,
    7: 4,
    8: 5,
    9: 36,
    11: 6,
    12: 7,
    14: 8,
    15: 9,
    17: 38,
    18: 10,
    19: 11,
    21: 12,
    23: 13,
    25: 14,
    26: 15,
    27: 16,
    28: 39,
    29: 17,
    30: 18,
    36: 19,
    37: 20,
    38: 40,
    0: 21,
    2: 22,
    6: 23,
    10: 24,
    16: 25,
    20: 26,
    22: 27,
    24: 28,
    32: 29,
    33: 30,
    34: 31,
}


def replay():
    rows, gold = dev_inputs()
    refs = reference(rows, gold)
    for path, digest in [
        (
            DIR / "decisions.json",
            "b185330e79b7c16bc8b6e8f924c3fd701e04b5a94055f7424b50b5ceee9396ea",
        ),
        (
            DIR / "extract.json",
            "91f9cd3458a9d4c18ea0b70e413a5fd193c246adc2e5a28c49e2c2e1e4afe59a",
        ),
        (ROOT / "sonnet.json", REVIEW["sonnet"][0]),
    ]:
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("changed output")
    out = {"c": score(rows, refs, read(ROOT / "opus.json"), C_MATCH)}
    log = read(DIR / "decisions.json")
    for name in ("d", "e"):
        selected = [
            (i, r) for i, r in enumerate(log) if name == "e" or r["origin"] == "opus"
        ]
        data = {k: {"stances": []} for k in rows}
        links = {}
        n = 0
        for i, r in selected:
            if r["status"] not in ("keep", "correct"):
                continue
            data[r["source_id"]]["stances"].append(r["final"])
            if i in MATCH:
                links[n] = MATCH[i]
            n += 1
        out[name] = score(rows, refs, data, links)
        out[name]["decisions"] = Counter(r["status"] for _, r in selected)
        out[name]["price"] = estimate([r for _, r in selected], name == "e")
    return out


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
