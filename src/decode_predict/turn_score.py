"""Reproduce reviewed DEV alignments. No calls. Indices follow frozen passage order."""

import json
from hashlib import sha256

from .gold_dev import dev_inputs
from .transform.turn import BANK, ROOT

# Flat prediction index -> flat nonempty grade index, before span intersection.
REVIEW = {
    "opus": (
        "21d07120665580f34f99f8d2bbe10da3b0866a7632bfb5cc5a1c57f716738d22",
        {
            1: 2,
            3: 3,
            4: 4,
            5: 5,
            7: 8,
            8: 9,
            9: 10,
            11: 11,
            12: 12,
            14: 13,
            15: 15,
            17: 16,
            18: 17,
            19: 18,
            21: 19,
            23: 20,
            25: 21,
            26: 22,
            27: 24,
            28: 23,
            29: 25,
            30: 26,
            36: 27,
            37: 28,
            38: 29,
        },
    ),
    "sonnet": (
        "0b0a7d22fb503d2dc6cb2a8850d6b068ff45d95bd70b190ceae8efbb9abbce8f",
        {
            1: 9,
            2: 12,
            3: 13,
            6: 16,
            7: 17,
            8: 18,
            10: 20,
            12: 23,
            13: 25,
            14: 26,
            15: 28,
        },
    ),
    "haiku": (
        "f8129ff08e6664e1292cf76afcf2da9b67a98b34f451363680158cbe727c18ed",
        {
            0: 3,
            1: 9,
            2: 12,
            3: 13,
            4: 14,
            7: 16,
            8: 17,
            9: 18,
            11: 20,
            13: 23,
            14: 25,
            15: 26,
            16: 28,
        },
    ),
}


def matrix(gold, preds, links):
    counts = [[0] * 4 for _ in range(4)]
    for i, g in enumerate(gold):
        counts[int(g["sign"]) + 1][3] += 1
    for i, p in enumerate(preds):
        row = 3
        if i in links:
            row = int(gold[links[i]]["sign"]) + 1
            counts[row][3] -= 1
        counts[row][int(p["sign"]) + 1] += 1
    metrics = {}
    for i in range(3):
        n = sum(r[i] for r in counts)
        m = sum(counts[i])
        tp = counts[i][i]
        metrics[str(i - 1)] = {
            "precision": tp / n if n else None,
            "recall": tp / m if m else None,
            "pass": bool(m and n and tp / n >= 0.9 and tp / m >= 0.7),
        }
    return {"matrix": counts, "signs": metrics}


def norm(s):
    return " ".join(s.split())


def score(rows, gold, data, links):
    if set(data) != set(rows) or len(set(links.values())) != len(links):
        raise ValueError("incomplete or duplicate")
    answers = {k: norm(r["answer_turn"]) for k, r in rows.items()}
    preds = []
    for k in rows:
        for s in data[k]["stances"]:
            q = norm(s["evidence_span"])
            if (
                not q
                or q.lower() not in answers[k].lower()
                or s["topic_code"] not in BANK
                or s["mode"] != "own"
                or s["value"] not in range(-2, 3)
                or s["sign"] != (s["value"] > 0) - (s["value"] < 0)
            ):
                raise ValueError(f"invalid prediction {k}")
            preds.append(dict(s, source_id=k))
    inside = {
        i: g
        for i, g in enumerate(gold)
        if norm(g["evidence_span"]) in answers[g["source_id"]]
    }
    strict = {}
    for i, j in links.items():
        p, g = preds[i], inside[j]
        if p["source_id"] != g["source_id"]:
            raise ValueError("different turns")
        a = answers[p["source_id"]]
        x, y = norm(p["evidence_span"]), norm(g["evidence_span"])
        left, right = a.lower().index(x.lower()), a.index(y)
        if max(left, right) < min(left + len(x), right + len(y)):
            strict[i] = j
    indices = {j: i for i, j in enumerate(inside)}
    return {
        "in_turn": matrix(
            list(inside.values()), preds, {i: indices[j] for i, j in strict.items()}
        ),
        "full": matrix(gold, preds, strict),
        "disjoint": sorted(set(links) - set(strict)),
    }


def main():
    rows, gold = dev_inputs()
    results = {}
    for name, (digest, links) in REVIEW.items():
        raw = (ROOT / f"{name}.json").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("re-review changed outputs")
        results[name] = score(rows, gold, json.loads(raw), links)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
