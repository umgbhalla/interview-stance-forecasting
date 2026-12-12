"""Blinded fresh validation. Match only by turn and evidence, never sign."""

import csv
import json
import re
from collections import Counter
from hashlib import sha256

from .label_report import alpha
from .panel import presence
from .turn_score import matrix
from .v1_merge import MANIFEST, ROOT, load, merge_batch, validate

FRESH = ROOT / "fresh-50"
NAMES = ("v1", "coderA", "coderB")


def coders():
    manifest = load(ROOT / "manifest.json", MANIFEST)
    blind = load(FRESH / "blind.json", manifest["fresh"]["sha256"])
    _, labels, _, receipts = merge_batch(
        FRESH, manifest["fresh"], manifest["appearances"]
    )
    data = {"v1": {k: [] for k in blind}}
    for s in labels:
        if s["status"] == "resolved":
            data["v1"][s["source_id"]].append(s)
    for name, path in [
        ("coderA", "coderA_opus.json"),
        ("coderB", "coderB_sonnet.json"),
    ]:
        coded = load(FRESH / path, receipts=receipts)
        validate(blind, coded)
        data[name] = {k: r["stances"] for k, r in coded.items()}
    return blind, data, receipts


def tokens(s):
    return set(re.findall(r"[a-z']+", s["evidence_span"].lower()))


def similarity(a, b):
    x, y = tokens(a), tokens(b)
    return len(x & y) / max(1, len(x | y))


def clusters(by_coder):
    groups = []
    for name, stances in by_coder.items():
        edges = []
        for j, s in enumerate(stances):
            for i, g in enumerate(groups):
                sim = max(similarity(s, other) for other in g.values())
                if sim >= 0.30:
                    edges.append((-sim, i, j))
        taken = set()
        for _, i, j in sorted(edges):
            if j not in taken and name not in groups[i]:
                groups[i][name] = stances[j]
                taken.add(j)
        groups.extend({name: s} for j, s in enumerate(stances) if j not in taken)
    return groups


def union(blind, data):
    rows = {}
    links = {}
    for k, r in blind.items():
        for i, g in enumerate(clusters({n: data[n][k] for n in NAMES})):
            key = sha256(f"fresh-panel-20261212|{k}|{i}".encode()).hexdigest()[:16]

            def rank(s, key=key):
                return sha256(
                    (key + s["target"] + s["claim"] + s["evidence_span"]).encode()
                ).digest()

            s = min(g.values(), key=rank)
            rows[key] = {
                "item_id": key,
                "question": r["host_question"],
                "passage": r["answer_turn"],
                "target": s["target"],
                "claimed_stance": s["claim"],
                "evidence_span": s["evidence_span"],
            }
            links[key] = (k, g)
    return rows, links


def export():
    blind, data, receipts = coders()
    rows, links = union(blind, data)
    path = FRESH / "adjudicate.csv"
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    print(
        len(rows),
        sha256(path.read_bytes()).hexdigest(),
        Counter(len(g) for _, g in links.values()),
    )
    (FRESH / "frozen-inputs.json").write_text(json.dumps(receipts, indent=2) + "\n")


def agreement(pairs):
    pairs = list(pairs)
    n = len(pairs)
    correct = sum(a == b for a, b in pairs)
    return {
        "correct": correct,
        "pairs": n,
        "fraction": correct / n if n else None,
        "alpha": alpha(pairs),
        "one_vs_rest": {
            str(sign): alpha((x == sign, y == sign) for x, y in pairs)
            for sign in (-1, 0, 1)
        },
    }


def compare(blind, items, reference):
    refs = []
    matches = {}
    proposed = []
    pairs = []
    for k, group in items:
        accepted = group.get("reference")
        if accepted is not None:
            refs.append(
                {"source_id": k, "sign": accepted, "evidence_span": group["span"]}
            )
        if reference in group:
            prediction = group[reference]
            if accepted is not None:
                matches[len(proposed)] = len(refs) - 1
                pairs.append((prediction["sign"], accepted))
            proposed.append(prediction)
    data = {k: {"stances": []} for k in blind}
    for k, group in items:
        if reference in group:
            data[k]["stances"].append(group[reference])
    metrics = matrix(refs, proposed, matches)
    for m in metrics["signs"].values():
        m.pop("pass")
    return {
        "presence": presence(blind, data, refs)["full"],
        "matched": agreement(pairs),
        **metrics,
    }


def evaluate():
    blind, data, receipts = coders()
    if receipts != load(FRESH / "frozen-inputs.json"):
        raise ValueError("fresh inputs changed")
    rows, links = union(blind, data)
    if (
        sha256((FRESH / "adjudicate.csv").read_bytes()).hexdigest()
        != "334f7291c217a9a651e32437d0790bf27c0e8f2ecc24318fff4de95d27930160"
    ):
        raise ValueError("changed packet")
    with (FRESH / "adjudicate.csv").open() as f:
        if list(csv.DictReader(f)) != [rows[k] for k in sorted(rows)]:
            raise ValueError("changed alignment")
    panel = FRESH / "adjudicate_panel.csv"
    with panel.open() as f:
        raw = list(csv.DictReader(f))
    votes = {r["item_id"]: r for r in raw}
    if votes.keys() != rows.keys() or len(raw) != len(rows):
        raise ValueError("panel ID coverage")
    items = []
    for key, (k, group) in links.items():
        v = votes[key]
        if v["panel_real_stance"] == "yes" and v["panel_sign"] in {"1", "0", "-1"}:
            group = {
                **group,
                "reference": int(v["panel_sign"]),
                "span": rows[key]["evidence_span"],
            }
        elif v["panel_real_stance"] != "no":
            raise ValueError(f"unresolved panel vote {key}")
        items.append((k, group))
    metrics = {n: compare(blind, items, n) for n in NAMES}
    metrics["panel_sha256"] = sha256(panel.read_bytes()).hexdigest()
    metrics["union"] = len(rows)
    metrics["kept"] = sum("reference" in g for k, g in items)
    metrics["v1_stop"] = (metrics["v1"]["matched"]["fraction"] or 0) < 0.90
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
