"""Offline C4/C11 quality report. One frozen assessment per TRAIN passage."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pandas as pd
import yaml

KEYS = ["source_id", "episode_id"]
LABELS = ["topic_code", "sign", "claim_id"]


def alpha(pairs):
    """Nominal Krippendorff alpha for two independent ratings per usable unit."""
    pairs = list(pairs)
    counts = Counter(value for pair in pairs for value in pair)
    n = 2 * len(pairs)
    different = sum(count * (n - count) for count in counts.values())
    if not different:
        return None
    return 1 - 2 * sum(a != b for a, b in pairs) * (n - 1) / different


def read(path, train, parents, *, queue=False):
    columns = KEYS if queue else KEYS + LABELS
    frame = pd.read_parquet(path, columns=columns)
    if (
        frame[KEYS].isna().any().any()
        or not frame.episode_id.isin(train).all()
        or not frame.source_id.is_unique
        or frame.source_id.eq("").any()
    ):
        raise ValueError(f"Expected unique TRAIN passages in {path.name}")
    if not queue:
        if (
            frame.claim_id.dropna().eq("").any()
            or not frame.topic_code.dropna().isin(parents).all()
            or not frame.sign.dropna().isin([-1, 0, 1]).all()
        ):
            raise ValueError("Invalid bank code or sign")
        frame["parent"] = frame.topic_code.map(parents)
    return frame.set_index("source_id")


def quality(gold, accepted, queue, first, second):
    if len(gold) != 100 or gold.isna().any().any():
        raise ValueError("Require 100 fully graded frozen gold passages")
    if not accepted.index.intersection(queue.index).empty:
        raise ValueError("Queued passages cannot enter T1")
    episodes = pd.concat([f.episode_id for f in [gold, accepted, queue, first, second]])
    if episodes.groupby(level=0).nunique().gt(1).any():
        raise ValueError("Conflicting episode IDs for a passage")
    if accepted.isna().any().any():
        raise ValueError("Incomplete accepted label")
    ratings = first.join(second, how="inner", lsuffix="_a", rsuffix="_b")
    result = {
        "queue": len(queue),
        "accepted": len(accepted),
        "queued_gold": len(gold.index.intersection(queue.index)),
        "gold": len(gold),
        "paired": {},
        "alpha": {},
        "correct": {},
    }
    aligned = accepted.reindex(gold.index)
    result["covered"] = int(aligned.episode_id.notna().sum())
    for field in ["topic_code", "parent", "sign"]:
        comparable = ratings
        matched = aligned[field].eq(gold[field])
        if field == "sign":
            same = (
                ratings.claim_id_a.eq(ratings.claim_id_b) & ratings.claim_id_a.notna()
            )
            comparable = ratings.loc[same]
            matched &= aligned.claim_id.eq(gold.claim_id)
            result["different_claim_pairs"] = int(
                (ratings.claim_id_a.notna() & ratings.claim_id_b.notna() & ~same).sum()
            )
            result["wrong_claim_gold"] = int(
                (aligned.claim_id.notna() & aligned.claim_id.ne(gold.claim_id)).sum()
            )
        pairs = comparable[[field + "_a", field + "_b"]].dropna()
        result["paired"][field] = len(pairs)
        result["alpha"][field] = alpha(pairs.itertuples(index=False, name=None))
        result["correct"][field] = int(matched.sum())
    result["gold_threshold_met"] = (
        min(result["correct"][key] for key in ("parent", "sign")) >= 90
    )
    return result


def render(results):
    lines = [
        "# C4 / C11 · TRAIN label quality",
        "",
        "Gold accuracy counts all 100 frozen passages. Missing and queued labels earn no credit. Wrong claims earn no sign credit. Zero is a recorded sign only.",
        "Nominal Krippendorff α uses paired independent ratings before adjudication, including disagreements sent to review. Sign α uses only the same canonical claim. Parentheses give paired counts. A dash means no pairs or no variation.",
        "Meeting both 90% gold thresholds alone does not authorize scaling. Each batch also needs at least 30 spot checks. The fresh 50 remains separate.",
        "",
        "| Version | Gold coverage | Exact topic | Parent | Sign | Gold thresholds | Review queue | Gold in queue | Wrong claim on gold | Different claims between raters | Topic α | Parent α | Sign α |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    covered = []
    for version, r in results.items():
        scores = []
        agreements = []
        conditional = []
        for key in ["topic_code", "parent", "sign"]:
            count = r["correct"][key]
            scores.append(f"{count}%")
            conditional.append(f"{count / r['covered']:.1%}" if r["covered"] else "—")
            a = r["alpha"][key]
            value = "—" if a is None else f"{a:.3f}"
            agreements.append(f"{value} ({r['paired'][key]})")
        cells = [
            version,
            f"{r['covered']}/100",
            *scores,
            "met" if r["gold_threshold_met"] else "missed",
            str(r["queue"]),
            str(r["queued_gold"]),
            str(r["wrong_claim_gold"]),
            str(r["different_claim_pairs"]),
            *agreements,
        ]
        lines.append("| " + " | ".join(cells) + " |")
        covered.append("| " + " | ".join([version, *conditional]) + " |")
    lines.extend(
        [
            "",
            "## Accuracy on covered gold only",
            "",
            "| Version | Exact topic | Parent | Sign |",
            "|---|---:|---:|---:|",
            *covered,
        ]
    )
    return "\n".join(lines) + "\n"


def build(subject, gold_path, versions, output):
    cfg = yaml.safe_load(subject.read_text())
    raw = (Path("data/derived") / cfg["subject"] / "splits.json").read_bytes()
    if sha256(raw).hexdigest() != cfg["split_sha256"]:
        raise ValueError("Frozen split mismatch")
    split = json.loads(raw)
    train = set(split["train"])
    if train.intersection(split["held_out"]):
        raise ValueError("Overlapping split")
    bank = pd.read_csv("research/topic_bank.csv", keep_default_na=False)
    parents = {r.id: r.parent or r.id for r in bank.itertuples()}
    gold = read(gold_path, train, parents)
    results = {}
    for path in versions:
        if path.name in results:
            raise ValueError("Duplicate version")
        files = [
            path / f"{name}.parquet"
            for name in ("t1", "review_queue", "haiku", "sonnet")
        ]
        frames = [
            read(f, train, parents, queue=f.stem == "review_queue") for f in files
        ]
        results[path.name] = quality(gold, *frames)
        results[path.name]["sha256"] = {
            f.name: sha256(f.read_bytes()).hexdigest() for f in files
        }
    output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "gold_sha256": sha256(gold_path.read_bytes()).hexdigest(),
        "versions": results,
    }
    (output / "quality.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    (output / "README.md").write_text(render(results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("subject", type=Path)
    cli.add_argument("gold", type=Path)
    cli.add_argument("versions", type=Path, nargs="+")
    cli.add_argument("--output", type=Path, default=Path("runs/label-quality"))
    args = cli.parse_args()
    build(args.subject, args.gold, args.versions, args.output)
