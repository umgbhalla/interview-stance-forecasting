"""Frozen TRAIN-internal disputes for the independent blind panel."""

import csv
import json
import sys
from hashlib import sha256

from .gold_dev import checked, inputs
from .transform.combo import ROOT, blind_cases, reference
from .turn_score import REVIEW, norm
from .turn_test_score import MATCH
from .turn_test_score import ROOT as TEST


def frames(split):
    rows, gold, manifest = inputs()
    if split == "dev":
        path = ROOT / "opus.json"
        digest, links = REVIEW["opus"]
    elif split == "test":
        path = TEST / "opus.json"
        digest, links = (
            "ba3b7d1421cd313799a4e646e9da833f6abb1151c6a434a81c281ecb90265821",
            MATCH,
        )
    else:
        raise ValueError("unknown split")
    turns = json.loads((path.parent / "blind.json").read_text())
    preds = json.loads("".join(checked(path, digest)))
    ids = {
        r["source_id"]
        for r in csv.DictReader(manifest.splitlines())
        if r["split"] == split
    }
    expected = {r["source_id"]: r for r in rows if r["source_id"] in ids}
    if (
        list(expected.items()) != list(turns.items())
        or set(turns) != set(preds)
        or len(turns) != 50
    ):
        raise ValueError("missing predictions")
    refs = [g for g in gold if g["source_id"] in turns and g["sign"]]
    flat = [dict(s, source_id=k) for k in turns for s in preds[k]["stances"]]
    if split == "dev":
        cases, anchors = blind_cases(turns, refs)
    else:
        strict = {i: j for i, j in links.items() if i != 13}
        anchors = [
            refs[j]
            for i, j in strict.items()
            if flat[i]["sign"] == int(refs[j]["sign"])
        ]
        cases = {f"p{i}": s for i, s in enumerate(flat) if i not in strict}
        cases.update({f"g{j}": g for j, g in enumerate(refs) if g not in anchors})
    if len(cases) != {"test": 27, "dev": 24}[split]:
        raise ValueError("unexpected disputes")
    return turns, preds, flat, refs, cases, anchors


def packet(split):
    turns, _, _, _, cases, _ = frames(split)
    result = {}
    for tag, s in cases.items():
        r = turns[s["source_id"]]
        id = sha256(f"panel-20261212|{split}|{tag}".encode()).hexdigest()[:16]
        result[id] = {
            "item_id": id,
            "question": r["host_question"],
            "passage": r["answer_turn"],
            "target": s["target"],
            "claimed_stance": s.get("claim_text", s.get("claim")),
            "evidence_span": s["evidence_span"],
        }
    return result


def presence(turns, preds, refs):
    result = {}
    for scope in ("full", "in_turn"):
        yes = {
            r["source_id"]
            for r in refs
            if scope == "full"
            or norm(r["evidence_span"]) in norm(turns[r["source_id"]]["answer_turn"])
        }
        predicted = {k for k, p in preds.items() if p["stances"]}
        n = len(turns)
        both = len(yes & predicted)
        neither = n - len(yes | predicted)
        agreement = (both + neither) / n
        chance = (len(yes) * len(predicted) + (n - len(yes)) * (n - len(predicted))) / (
            n * n
        )
        result[scope] = {
            "both": both,
            "reference_only": len(yes - predicted),
            "candidate_only": len(predicted - yes),
            "neither": neither,
            "agreement": agreement,
            "kappa": (agreement - chance) / (1 - chance) if chance != 1 else None,
        }
    return result


def diagnostics():
    result = {}
    for split in ("dev", "test"):
        turns, preds, _, refs, _, _ = frames(split)
        result[split] = presence(turns, preds, refs)
        if split == "dev":
            result["dev_opus_adjudicated"] = presence(
                turns, preds, reference(turns, refs)
            )
    return result


def main():
    if sys.argv[1:] == ["presence"]:
        print(json.dumps(diagnostics(), indent=2))
        return
    if sys.argv[1:] != ["export"]:
        raise SystemExit("choose presence or export")

    for split, path in [
        ("dev", ROOT / "adjudicate-v2.csv"),
        ("test", TEST / "adjudicate.csv"),
    ]:
        data = packet(split)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(next(iter(data.values()))))
            w.writeheader()
            w.writerows(data[k] for k in sorted(data))
        print(path, len(data), sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
