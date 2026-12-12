"""Apply row-level overrides from a DEV-only owner CSV. Never modify the sheet or original grades."""

import csv
import json
from hashlib import sha256

from .transform.turn import ROOT

DIGEST = "7fc856058cbca0eab1c9eb3b2d64b3f838c6fbaa285b5127866dd814edd7d670"


def vote(row):
    value = row["owner_real_stance"].strip().lower()
    sign = row["owner_sign"].strip()
    if value in {"drop", "no", "0", "false", "n"} and not sign:
        return None
    if value in {"keep", "yes", "1", "true", "y"} and sign in {"-1", "0", "1", "+1"}:
        return int(sign)
    raise ValueError(f"Incomplete or inconsistent vote for {row['item_id']}")


def compare(mapping, filled):
    ids = {r["item_id"] for r in mapping}
    if not (
        len(mapping) == len(filled) == len(ids) == 24
        and all(ids)
        and ids == {r["item_id"] for r in filled}
    ):
        raise ValueError("Expected exactly the same 24 unique DEV IDs")
    owner = {
        r["item_id"]: vote(r)
        for r in filled
        if r["owner_real_stance"].strip() or r["owner_sign"].strip()
    }
    compared = outside = both_kept = same_sign = same_decision = joint = 0
    for row in mapping:
        if row["opus_decision"] == "outside_turn":
            outside += 1
            continue
        if row["item_id"] not in owner:
            continue
        compared += 1
        expected = int(row["opus_sign"]) if row["opus_decision"] == "keep" else None
        actual = owner[row["item_id"]]
        same_decision += (expected is None) == (actual is None)
        joint += expected == actual
        if expected is not None and actual is not None:
            both_kept += 1
            same_sign += expected == actual
    summary = {
        "keep_drop": [same_decision, compared],
        "sign_on_mutual_keeps": [same_sign, both_kept],
        "joint": [joint, compared],
        "outside_turn": outside,
        "overrides": len(owner),
    }
    return summary, owner


def main():
    mapping = ROOT / "adjudication-for-owner.csv"
    if sha256(mapping.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Owner mapping changed")
    with (
        mapping.open(newline="") as f,
        (ROOT / "owner-filled.csv").open(encoding="utf-8-sig", newline="") as g,
    ):
        rows = list(csv.DictReader(f))
        summary, owner = compare(rows, list(csv.DictReader(g)))
    print(json.dumps(summary))
    selected = []
    for row in rows:
        key = row["item_id"]
        if key in owner:
            decision = "drop" if owner[key] is None else "keep"
            sign = owner[key]
        else:
            decision = row["opus_decision"]
            sign = row["opus_sign"]
        selected.append(
            {
                "item_id": key,
                "decision": decision,
                "owner_override": key in owner,
                "sign": sign,
                "outside_turn": row["opus_decision"] == "outside_turn",
            }
        )
    with (ROOT / "owner-selected.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)


if __name__ == "__main__":
    main()
