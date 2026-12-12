"""Deterministic training diagnostics. No text or human judgments in the output."""

import csv
import json
from collections import Counter, defaultdict
from statistics import median


def sign(stance):
    if stance not in (-2, -1, 0, 1, 2):
        raise ValueError("Invalid stance")
    return (stance > 0) - (stance < 0)


def audit_stats(audit):
    result = {"rows": len(audit)}
    for prefix in ("sonnet", "reextracted"):
        pairs = [
            (int(r["stance"]), int(r[prefix + "_stance"]))
            for r in audit
            if r[prefix + "_stance"] != ""
        ]
        result[prefix] = {
            "usable": len(pairs),
            "exact": sum(a == b for a, b in pairs),
            "same_sign": sum(sign(a) == sign(b) for a, b in pairs),
            "opposite": sum(a * b < 0 for a, b in pairs),
            "sign_matrix": [
                [
                    sum(sign(a) == i and sign(b) == j for a, b in pairs)
                    for j in (-1, 0, 1)
                ]
                for i in (-1, 0, 1)
            ],
        }
    return result


def counts(rows):
    n = len(rows)
    neg = sum(r["sign"] < 0 for r in rows)
    return {"records": n, "negative": neg, "negative_share": neg / n if n else None}


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["episode_id"]].append(r)
    sizes = [len(g) for g in grouped.values()]
    by_year = defaultdict(list)
    for r in rows:
        start = int(r["date"][:4]) // 5 * 5
        by_year[f"{start}-{start + 4}"].append(r)
    return {
        **counts(rows),
        "episodes": len(sizes),
        "median_nonempty": median(sizes) if sizes else None,
        "largest": max(grouped, key=lambda k: len(grouped[k]), default=None),
        "maximum": max(sizes, default=0),
        "periods": {
            year: {**counts(group), "episodes": len({r["episode_id"] for r in group})}
            for year, group in sorted(by_year.items())
        },
    }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report(root, out, rows, records):
    with (root / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    with (out / "manifest.csv").open() as f:
        manifest = list(csv.DictReader(f))
    train = set(json.loads((out / "splits.json").read_text())["train"])
    if any(r["episode_id"] not in train for r in rows + records + audit):
        raise ValueError("Outside training split")
    selected = {r["source_id"] for r in records}
    ledger = [
        {
            "source_id": r["source_id"],
            "episode_id": r["episode_id"],
            "status": r["status"],
            "included": r["source_id"] in selected,
        }
        for r in rows
    ]
    write_csv(out / "host_coverage.csv", ledger)
    episodes = []
    for m in manifest:
        key = m["id"]
        if key not in train:
            continue
        original = [r for r in rows if r["episode_id"] == key]
        paired = [r for r in records if r["episode_id"] == key]
        episodes.append(
            {
                "episode_id": key,
                "date": m["date"],
                "source": m["source"],
                **counts(original),
                **{"host_" + k: v for k, v in counts(paired).items()},
                "questions": len({r["question_id"] for r in paired}),
            }
        )
    write_csv(out / "host_episodes.csv", episodes)
    signs = defaultdict(set)
    for r in records:
        signs[r["question_id"]].add(r["sign"])
    result = {
        "audit": audit_stats(audit),
        "all": summarize(rows),
        "paired": summarize(records),
        "publisher_paired": summarize(
            [r for r in records if r["attribution_method"] == "publisher_label"]
        ),
        "questions": len(signs),
        "multiple_signs": sum(len(v) > 1 for v in signs.values()),
        "excluded": dict(Counter(r["status"] for r in ledger if not r["included"])),
    }
    (out / "host_summary.json").write_text(json.dumps(result, indent=2) + "\n")
