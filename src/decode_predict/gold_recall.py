"""Blind GOLD100 extraction audit. No fitting, model calls or answer text exports."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .host_eval import sha
from .transform.extract import chunks

# Reviewed target equivalences on the pinned evidence only. The values are the
# gold stance numbers within the answer turn. No sign or topic enters matching.
TARGETS = {
    "p2:8:195": 1,
    "p2:9:184": 2,
    "p2:52:0": 2,
    "p2:126:0": 1,
    "p2:132:0": 1,
    "new-again-ben-affleck:7:342": 2,
}
PINS = {
    "splits.json": "61cc1b5634c3cb9bad04babd3207efeefd567a39e7f2265603f4fd819c4d0e04",
    "gold100-passages.csv": "6aba8fad6e214e10f3e2ae688320cfb0bc4addfaf1f94f304dda7131b3dd9c28",
    "gold100-graded.csv": "f6743f9846e5f74be80c6f6240a71fdb2fa6709ca747028b59dc0eccb6c5703c",
    "labels-r6-topicv3.parquet": "b7b6f3a08391ea1210e0aba3c46cbb7d3c41cf30e2e57eecf1b6409497714014",
    "t1.parquet": "9929affed4fed972f8b3b1adbbb01718760aa5a2acd457df8442a7dcc3ff385e",
    "spot-stance-gold-6-b1.json": "593a73c3983c820a58d86d8a0561758dd2e7a527f4c3fb86a98e8678fe20cb18",
    "spot-stance-gold-6-b2.json": "b22086bcb2f659999aa8672439a93fd3737bec47d56bbf01ff48edf399acefd6",
}


def pinned(path):
    if sha(path) != PINS[path.name]:
        raise ValueError(f"Changed audit input {path.name}")
    return path


def turn(key):
    return key.rsplit(":", 1)[0] + ":0"


def match(passages, gold, machine, targets, processed):
    """Pair once by exact answer turn, overlapping evidence and reviewed object."""
    answers = passages.set_index("source_id", verify_integrity=True)
    indexed = gold.set_index(["source_id", "stance_n"], verify_integrity=True)
    pairs = {}
    fp = []
    for m in machine.itertuples():
        key = turn(m.source_id)
        if key not in answers.index:
            continue
        row = answers.loc[key]
        if (
            row.episode_id != m.episode_id
            or row.question_id != m.question_id
            or not 0 <= m.span_start < m.span_end <= len(row.answer_turn)
            or row.answer_turn[m.span_start : m.span_end] != m.quote
        ):
            raise ValueError("R6 evidence or passage mismatch")
        if m.source_id not in targets:
            raise ValueError("Unreviewed target")
        number = targets[m.source_id]
        if number is None:
            fp.append(m.source_id)
            continue
        pair = (key, number)
        if pair in pairs or pair not in indexed.index:
            raise ValueError("Duplicate or missing target")
        evidence = indexed.loc[pair, "evidence_span"]
        start = row.answer_turn.find(evidence)
        if (
            start < 0
            or row.answer_turn.count(evidence) != 1
            or max(start, m.span_start) >= min(start + len(evidence), m.span_end)
        ):
            raise ValueError("Target without unique overlapping evidence")
        pairs[pair] = m
    ledger = []
    for g in gold.itertuples():
        row = answers.loc[g.source_id]
        if g.episode_id != row.episode_id or g.question_id != row.question_id:
            raise ValueError("Gold passage mismatch")
        m = pairs.get((g.source_id, g.stance_n))
        locations = processed[g.source_id]
        if g.evidence_span not in row.answer_turn:
            scope = "outside_turn"
        elif not locations:
            scope = "no_chunk"
        elif any(g.evidence_span in text for text in locations):
            scope = "single_chunk"
        else:
            scope = "partial_or_split"
        ledger.append(
            {
                "source_id": g.source_id,
                "stance_n": int(g.stance_n),
                "scope": scope,
                "on_target": g.on_question_target == "yes",
                "gold": int(g.sign),
                "machine_id": m.source_id if m else None,
                "prediction": int(m.sign) if m else "miss",
                "parent_correct": bool(
                    m and m.answer_topic_parent == g.ref_topic_parent
                ),
                "leaf_correct": bool(m and m.answer_topic_leaf == g.ref_topic_leaf),
            }
        )
    return pd.DataFrame(ledger), fp


def summarize(rows):
    matrix = {
        str(y): [
            int((rows.loc[rows.gold == y, "prediction"] == k).sum())
            for k in [-1, 0, 1, "miss"]
        ]
        for y in [-1, 0, 1]
    }
    found = rows.machine_id.notna()
    return {
        "stances": len(rows),
        "passages": rows.source_id.nunique(),
        "matches": int(found.sum()),
        "passages_with_match": rows.loc[found, "source_id"].nunique(),
        "sign_correct": int(rows.prediction.eq(rows.gold).sum()),
        "parent_correct": int(rows.parent_correct.sum()),
        "leaf_correct": int(rows.leaf_correct.sum()),
        "matrix": matrix,
    }


def audit(data, graded, output):
    raw = data / "raw/ben-affleck"
    derived = data / "derived/ben-affleck"
    split = json.loads(pinned(derived / "splits.json").read_text())
    passages = pd.read_csv(pinned(raw / "gold100-passages.csv"))
    labels = pd.read_csv(pinned(graded))
    r6 = pd.read_parquet(pinned(derived / "labels-r6-topicv3.parquet"))
    spans = pd.read_parquet(
        pinned(derived / "pilot-gold-r6/t1.parquet"),
        columns=["source_id", "quote", "span_start", "span_end", "stance"],
    )
    if (
        len(passages) != 100
        or set(labels.source_id) != set(passages.source_id)
        or set(split["train"]) & set(split["held_out"])
        or any(
            not frame.episode_id.isin(split["train"]).all()
            for frame in (passages, labels, r6)
        )
    ):
        raise ValueError("Invalid frozen TRAIN scope")
    machine = r6.merge(spans, on=["source_id", "stance"], validate="one_to_one")
    if len(machine) != len(r6):
        raise ValueError("Missing R6 spans")
    receipts = {}
    for i in [1, 2]:
        receipt = pinned(raw / f"pilot/spot-stance-gold-6-b{i}.json")
        receipts.update(json.loads(receipt.read_text()))
    processed = defaultdict(list)
    inputs = [
        {
            "date": x.date,
            "episode_id": x.episode_id,
            "turn_id": int(x.source_id.rsplit(":", 2)[1]),
            "text": x.answer_turn,
        }
        for x in passages.itertuples()
    ]
    for chunk in chunks(inputs):
        key = chunk["source_id"]
        if key not in receipts:
            raise ValueError("Unverified chunk")
        processed[turn(key)].append(chunk["chunk"])
    emitted = {
        k
        for k, v in receipts.items()
        if v is not None and turn(k) in set(passages.source_id)
    }
    if emitted != set(TARGETS) or emitted != set(
        machine.loc[machine.source_id.map(turn).isin(passages.source_id), "source_id"]
    ):
        raise ValueError("R6 receipts disagree with reviewed links")
    n = len(processed)
    gold = labels[labels.gradable == "yes"]
    rows, fp = match(passages, gold, machine, TARGETS, processed)
    result = {
        "pins": PINS,
        "passages": len(passages),
        "processed_passages": n,
        "chunks": sum(map(len, processed.values())),
        "false_positive_ids": fp,
        "all": summarize(rows),
        "on_target": summarize(rows[rows.on_target]),
        "in_turn": summarize(rows[rows.scope != "outside_turn"]),
        "scope": {key: summarize(g) for key, g in rows.groupby("scope")},
    }
    output.mkdir(exist_ok=True, parents=True)
    rows.to_csv(output / "matches.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "pins"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("graded", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/gold-recall"))
    args = parser.parse_args()
    audit(args.data, args.graded, args.output)
