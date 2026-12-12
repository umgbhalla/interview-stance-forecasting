"""Export only the 24 DEV disputes, without coder names or original votes."""

import csv
from hashlib import sha256

from .gold_dev import dev_inputs
from .transform.combo import DIR, ROOT, blind_cases, read, reference


def owner_rows():
    rows, gold = dev_inputs()
    reference(rows, gold)
    decisions = read(DIR / "adjudication.json")
    cases, _ = blind_cases(rows, gold)
    items = []
    for key, s in cases.items():
        turn = rows[s["source_id"]]
        decision = decisions[key]
        status = (
            "outside_turn"
            if decision.get("outside")
            else "keep"
            if decision["keep"]
            else "drop"
        )
        opaque = sha256(
            f"owner-dev|{s['source_id']}|{s['target']}|{s['evidence_span']}".encode()
        ).hexdigest()[:16]
        items.append(
            {
                "item_id": opaque,
                "passage_id": s["source_id"],
                "question": turn["host_question"],
                "passage": turn["answer_turn"],
                "target": s["target"],
                "claimed_stance": s.get("claim_text", s.get("claim")),
                "evidence_span": s["evidence_span"],
                "opus_decision": status,
                "opus_sign": decision["sign"] if status == "keep" else "",
                "opus_reason": decision.get(
                    "reason", "Evidence outside this answer. No in-turn decision."
                ),
                "owner_real_stance": "",
                "owner_sign": "",
            }
        )
    if len({r["item_id"] for r in items}) != 24:
        raise ValueError("duplicate or missing owner items")
    return sorted(items, key=lambda r: r["item_id"])


def main():
    items = owner_rows()
    with (ROOT / "adjudication-for-owner.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


if __name__ == "__main__":
    main()
