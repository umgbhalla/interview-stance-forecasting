"""Freeze blind TRAIN passages without consulting machine predictions."""

import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from .appearances import unique_questions
from .audit_design import allocate
from .ingest import frozen_ingest
from .questions import ELIGIBLE, pair_turns
from .transform.pilot import digest, save

SEED = "d72eeb789a8f152cfc64bde69740f7cf"


def draw(turns, blocked, owner, seed, size=100):
    blocked_turns = {k.rsplit(":", 1)[0] for k in blocked if ":q:" not in k}
    blocked_questions = blocked | {
        r["question_id"]
        for r in turns
        if f"{r['episode_id']}:{r['turn_id']}" in blocked_turns
    }
    candidates = [
        r
        for r in turns
        if r["status"] in ELIGIBLE
        and r["question_id"] not in blocked_questions
        and r["text"].strip()
    ]
    groups = defaultdict(list)
    for r in unique_questions(candidates, owner):
        groups[r["episode_id"], r["source"]].append(r)
    counts = allocate({k: len(g) for k, g in groups.items()}, size)
    design = []
    passages = []
    for cell, g in sorted(groups.items()):
        n = counts[cell]
        for rank, r in enumerate(
            sorted(
                g, key=lambda r: sha256(f"{seed}|{r['question_id']}".encode()).digest()
            ),
            1,
        ):
            key = f"{r['episode_id']}:{r['turn_id']}:0"
            ids = {
                "source_id": key,
                "episode_id": cell[0],
                "attribution_method": cell[1],
                "question_id": r["question_id"],
            }
            design.append(
                {
                    **ids,
                    "selected": int(rank <= n),
                    "N_h": len(g),
                    "n_h": n,
                    "probability": n / len(g),
                }
            )
            if rank <= n:
                passages.append(
                    {
                        **ids,
                        "date": r["date"],
                        "host_question": r["question"],
                        "answer_turn": r["text"],
                    }
                )
    return design, passages


def main():
    root = Path("data/raw/ben-affleck")
    out = Path("data/derived/ben-affleck")
    cfg = yaml.safe_load(Path("configs/ben-affleck.yaml").read_text())
    _, rows, split, split_hash = frozen_ingest(root, out, cfg)
    turns = list(
        pair_turns(
            root,
            cfg,
            yaml.safe_load(Path("configs/hosts/ben-affleck.yaml").read_text()),
            rows,
        )
    )
    if any(r["episode_id"] not in split["train"] for r in turns):
        raise ValueError("Nontraining turn")
    with (out / "appearances.csv").open() as f:
        owner = {r["episode_id"]: r["appearance_id"] for r in csv.DictReader(f)}
    blocked = set(
        yaml.safe_load(Path("configs/audits/ben-affleck.yaml").read_text())[
            "exclude_questions"
        ]
    )
    blocked.update(
        r["question_id"]
        for r in pq.read_table(root / "host_inputs_v3.parquet").to_pylist()
        if r["ref_topic_parent"].startswith(("X", "N"))
    )
    prior = Path.home() / "projects/decode-predict/decode-predict/audit/audit-4552.csv"
    files = [prior, *sorted(Path("..").glob("01a269f5-*/runs/pilot/*.csv"))]
    if not any(p.name == "stance-1.csv" for p in files) or not any(
        p.name == "host-target-stance-1.csv" for p in files
    ):
        raise ValueError("Missing pilot exclusions")
    for path in files:
        with path.open() as f:
            for row in csv.DictReader(f):
                blocked.update(
                    row[k] for k in ("source_id", "question_id") if row.get(k)
                )
    design, passages = draw(turns, blocked, owner, SEED)
    save(
        out / "gold100-design.json",
        {
            "seed": SEED,
            "split": split_hash,
            "exclusions": sorted(blocked),
            "frame_hash": digest(turns),
            "passages_hash": digest(passages),
            "design": design,
        },
    )
    path = root / "gold100-passages.csv"
    if not path.exists():
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=passages[0])
            writer.writeheader()
            writer.writerows(passages)
    with path.open() as f:
        if list(csv.DictReader(f)) != passages:
            raise ValueError("Blind sheet changed")
    print(
        path.resolve(),
        len(passages),
        len(design),
        sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
