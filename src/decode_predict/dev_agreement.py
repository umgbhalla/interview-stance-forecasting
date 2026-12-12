"""C4 DEV-only quality summary from frozen, independently reviewed claim links."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

from .host_eval import sha
from .label_report import alpha
from .turn_score import REVIEW

SPLIT = "e2423bccd6b06b569b778cfa8a8fb0b96ea2465f0df03b6ae37aa897f5a6bb0d"
HOSTS = "10426710761cd96c6b85d9a9c6258cf5fb739e79fad6660ac64e5e4a8c55e643"


def paired(rows, links, disjoint):
    """Retain every linked claim, including repeated claims in the same passage."""
    if (
        not set(disjoint) <= links.keys()
        or len(set(links.values())) != len(links)
        or any(i < 0 or i >= len(rows) for i in links)
    ):
        raise ValueError("Invalid one-to-one DEV alignment")
    return {j: rows[i] for i, j in links.items() if i not in disjoint}


def agreement(left, right):
    common = sorted(left.keys() & right.keys())
    if any(left[k]["source_id"] != right[k]["source_id"] for k in common):
        raise ValueError("Cross-passage match")
    scores = {}
    for field in ("topic_code", "parent", "sign"):
        pairs = [(left[k][field], right[k][field]) for k in common]
        scores[field] = alpha(pairs)
    for sign in (-1, 0, 1):
        scores[str(sign)] = alpha(
            (left[k]["sign"] == sign, right[k]["sign"] == sign) for k in common
        )
    return len(common), scores


def accuracy(matrix):
    """Denominators are reference stances. Count unmatched proposals separately."""
    hits = sum(matrix[i][i] for i in range(3))
    return hits, sum(map(sum, matrix[:3])), sum(matrix[3][:3])


def render(root):
    manifest = Path("configs/audits/gold100-split.csv")
    hosts = root / "dev-host.csv"
    if sha(manifest) != SPLIT or sha(hosts) != HOSTS:
        raise ValueError("Changed DEV input")
    with manifest.open() as f:
        dev = {r["source_id"] for r in csv.DictReader(f) if r["split"] == "dev"}
    with hosts.open() as f:
        ids = [r["source_id"] for r in csv.DictReader(f)]
    if len(ids) != 50 or set(ids) != dev:
        raise ValueError("Unexpected DEV membership")
    with Path("research/topic_bank.csv").open() as f:
        parents = {r["id"]: r["parent"] or r["id"] for r in csv.DictReader(f)}
    if (
        sha(Path("reports/turn-dev.json"))
        != "b4ef4d31a681ea685f5e18aa869b26d1764c34a3309a08a1bff03d4d466ba78d"
        or sha(Path("reports/combo-dev.json"))
        != "168d613da8ec79d32221edfddda3669ce783ffda7c590b1e9d2020f99c9c27ae"
    ):
        raise ValueError("Changed DEV metrics. Review the claim alignment again")
    original = json.loads(Path("reports/turn-dev.json").read_text())
    revised = json.loads(Path("reports/combo-dev.json").read_text())
    ratings = {}
    for name, (pin, links) in REVIEW.items():
        path = root / f"{name}.json"
        if sha(path) != pin:
            raise ValueError("Changed coder output")
        data = json.loads(path.read_text())
        if data.keys() != dev:
            raise ValueError("Changed DEV membership")
        rows = [
            {
                "source_id": key,
                "sign": s["sign"],
                "topic_code": s["topic_code"],
                "parent": parents[s["topic_code"]],
            }
            for key in ids
            for s in data[key]["stances"]
        ]
        group = paired(rows, links, original[name]["disjoint"])
        matrix = original[name]["full"]["matrix"]
        for i in range(3):
            if sum(r["sign"] == i - 1 for r in group.values()) != sum(
                row[i] for row in matrix[:3]
            ) or sum(r["sign"] == i - 1 for r in rows) != sum(row[i] for row in matrix):
                raise ValueError("Reviewed alignment differs from archived counts")
        ratings[name] = group
    lines = [
        "# Ben Affleck · DEV label quality",
        "",
        "These are 50 TRAIN development passages. The independent production double-code and its 15% overlap are pending. No production alpha or review-queue size is available.",
        "",
        "## Sign recovery by reference version",
        "",
        "Each fraction counts correct signs over all reference stances, including misses. In-turn requires evidence in the supplied answer. Full DEV retains expanded-context evidence. Extra outputs have no matched claim. Contested decisions are recorded separately from the production queue.",
        "",
        "| Reference | Engine or path | In-turn | Full DEV | Extras | Contested |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for version, results in [("Original proxy", original), ("Adjudicated", revised)]:
        for name, r in results.items():
            values = []
            for scope in ("in_turn", "full"):
                hits, n, extra = accuracy(r[scope]["matrix"])
                values.append(f"{hits}/{n} ({hits / n:.1%})")
            contested = r.get("decisions", {}).get("contested", "—")
            lines.append(
                f"| {version} | {name} | {' | '.join(values)} | {extra} | {contested} |"
            )
    lines.extend(
        [
            "",
            "Adjudication changed the reference and used the Opus agent disagreements. The two sets of fractions cannot be used as a head-to-head ranking. See [original matching](turn-dev.md) and [adjudication and paths c–e](combo-dev.md).",
            "",
            "## Diagnostic Krippendorff alpha",
            "",
            "Pairs share a reviewed original DEV claim and overlapping evidence. Two claims in one passage can each count. Alpha uses nominal categories. Class columns test one sign versus the rest. A dash indicates no variation or no pairs.",
            "",
            "| Pair | Claims | Leaf | Parent | Sign | Negative | Neutral | Positive |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a, b in combinations(sorted(ratings), 2):
        n, scores = agreement(ratings[a], ratings[b])
        values = " | ".join("—" if v is None else f"{v:.3f}" for v in scores.values())
        lines.append(f"| {a} / {b} | {n} | {values} |")
    lines.extend(
        [
            "",
            "Conditioning on both engines finding a claim can inflate agreement. The small overlap cannot certify extraction quality or meet the production double-coding requirement. The engines also received different context. No adjudicated output was used as an independent rating.",
            "",
            "Reproduce offline with `python -m decode_predict.dev_agreement PATH_TO_TURN_DEV` from the repository root. Supply the private DEV directory with dev-host.csv and the three frozen coder files. The report uses only DEV and exports aggregates.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(render(parser.parse_args().root), end="")
