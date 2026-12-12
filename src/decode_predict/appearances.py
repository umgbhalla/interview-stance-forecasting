"""C7 screening for duplicate appearances before constructing a TRAIN frame."""

import csv
import re
from collections import defaultdict
from datetime import date
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from .host_audit import write_csv
from .ingest import frozen_ingest


def shingles(text):
    words = re.findall(r"\w+", text.casefold())
    width = min(len(words), 5)
    return (
        {tuple(words[i : i + width]) for i in range(len(words) - width + 1)}
        if words
        else set()
    )


def appearances(manifest, split, shows, turns):
    records = {r["id"]: r for r in manifest}
    train = set(split["train"])
    held = set(split["held_out"])
    if (
        train & held
        or set(records) != train | held
        or set(shows) != set(records)
        or not all(shows.values())
    ):
        raise ValueError("Incomplete or overlapping split/show metadata")
    speech = defaultdict(set)
    for r in turns:
        if r["episode_id"] not in train:
            raise ValueError("TRAIN only")
        speech[r["episode_id"]].update(shingles(r["text"]))
    owner = {k: k for k in records}

    def priority(k):
        return records[k]["source"] != "publisher_label", records[k]["date"], k

    for a, b in combinations(records, 2):
        gap = abs(
            (
                date.fromisoformat(records[a]["date"])
                - date.fromisoformat(records[b]["date"])
            ).days
        )
        if gap > 2 or shows[a].casefold() != shows[b].casefold():
            continue
        if a in held or b in held:
            raise ValueError(
                f"Unresolved held-out candidate {a}, {b}. Stop before text access"
            )
        union = speech[a] | speech[b]
        if not union:
            raise ValueError("Missing speaker text")
        if len(speech[a] & speech[b]) / len(union) >= 0.30:
            cluster = {owner[a], owner[b]}
            primary = min(cluster, key=priority)
            owner = {k: primary if v in cluster else v for k, v in owner.items()}
    if {owner[k] for k in held} & {owner[k] for k in train}:
        raise ValueError("Appearance crosses split")
    return owner


def unique_questions(rows, owner):
    result = {}
    for r in rows:
        ep = r["episode_id"]
        if ep != owner[ep] or not r["question_id"]:
            continue
        key = r["question_id"]
        if key in result and any(
            r[k] != result[key][k] for k in ("episode_id", "question")
        ):
            raise ValueError("Conflicting question ID")
        result.setdefault(key, r)
    return list(result.values())


def main():
    root = Path("data/raw/ben-affleck")
    out = Path("data/derived/ben-affleck")
    manifest, turns, split, _ = frozen_ingest(
        root, out, yaml.safe_load(Path("configs/ben-affleck.yaml").read_text())
    )
    with open("configs/appearances.csv") as f:
        shows = {r["episode_id"]: r["show"] for r in csv.DictReader(f)}
    owner = appearances(manifest, split, shows, turns)
    rows = pq.read_table(root / "host_records.parquet").to_pylist()
    questions = unique_questions(rows, owner)
    write_csv(
        out / "appearances.csv",
        [
            {"episode_id": k, "appearance_id": v, "primary": int(k == v)}
            for k, v in owner.items()
        ],
    )
    write_csv(
        out / "appearance-questions.csv",
        [
            {"question_id": r["question_id"], "appearance_id": owner[r["episode_id"]]}
            for r in questions
        ],
    )
    print(
        len(owner),
        "episodes",
        len(set(owner.values())),
        "appearances",
        len(questions),
        "distinct TRAIN questions",
    )


if __name__ == "__main__":
    main()
