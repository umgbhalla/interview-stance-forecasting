"""Prepare the private V1 TRAIN frame and the fresh validation draw, without model calls."""

import csv
import json
from collections import Counter
from hashlib import sha256

import pyarrow.parquet as pq

from .label_manifest import ROOT

SEED = "dp-fresh-20261212-v1"
HASHES = {
    "legacy": "016f6f74801e64d7a3fe70a0912c322cd0d1a543859a79d6348999435f511752",
    "broadcast": "5c59930e28f315d3d92bc733b95d24e0ca95128a6a97a6c07ead02f604b9c174",
    "gov": "166d5a49df6092b52f4d89aeade7d7421d4b8441cd0e279ae5bedbb8b6e82cd1",
    "print": "866220c2871a10653dceaa7018170731a35c962123ebfb959a021334562e94ac",
    "inventory": "d551dc2cb1d8a3a775e5d1d2a2df1cf4571a01122d83c41ee4d42dabb341d13f",
    "registry": "105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03",
}


def pinned(name, path):
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"changed {name}")
    return path


def fresh(rows, lanes):
    ids = [k for k in rows if lanes[k] != "legacy"]
    seen = set()
    result = {}
    for k in sorted(ids, key=lambda s: sha256(f"{SEED}|{s}".encode()).digest()):
        q = rows[k]["question_id"]
        if q not in seen:
            result[k] = rows[k]
            seen.add(q)
            if len(result) == 50:
                return result
    raise ValueError("not enough distinct new TRAIN questions")


def load(base):
    registry = json.loads(pinned("registry", base / "registry.json").read_bytes())
    with pinned("inventory", base / "freeze-01-r1-pairing-candidates.csv").open() as f:
        inventory = {r["episode_id"]: r for r in csv.DictReader(f)}
    if not set(inventory) <= set(registry["train"]) - set(registry["held_out_v2"]):
        raise ValueError("non-TRAIN source")
    rows = {}
    lanes = {}
    appearances = {}
    seen = set()
    for lane in ["legacy", "broadcast", "gov", "print"]:
        path = pinned(lane, base / f"{lane}.parquet")
        table = pq.read_table(path, filters=[("episode_id", "in", list(inventory))])
        for r in table.to_pylist():
            if not r["question_id"]:
                continue
            episode = r["episode_id"]
            meta = inventory[episode]
            source = f"{episode}:{r['turn_id']}:0"
            pair = (r["question"], r["text"])
            if source in rows or pair in seen or not all(s.strip() for s in pair):
                raise ValueError("invalid or duplicate pair")
            if (
                str(r["date"]) != meta["appearance_date"]
                or str(r["date"]) >= registry["cutoff_exclusive"]
            ):
                raise ValueError("date mismatch")
            seen.add(pair)
            lanes[source] = lane
            appearances[episode] = meta["appearance_id"]
            rows[source] = {
                "source_id": source,
                "episode_id": episode,
                "attribution_method": r.get("attribution_method", r.get("source")),
                "question_id": r["question_id"],
                "date": str(r["date"]),
                "host_question": r["question"],
                "answer_turn": r["text"],
            }
    return dict(sorted(rows.items())), lanes, appearances


def save(path, data):
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"cannot replace frozen {path}")
    else:
        with path.open("xb") as out:
            out.write(payload)
    return sha256(payload).hexdigest()


def main():
    rows, lanes, appearances = load(ROOT / "inputs")
    sample = fresh(rows, lanes)
    keys = list(rows)
    batches = []
    for start in range(0, len(keys), 50):
        batch = {k: rows[k] for k in keys[start : start + 50]}
        path = f"batch-{start // 50 + 1:03d}/blind.json"
        batches.append(
            {"file": path, "count": len(batch), "sha256": save(ROOT / path, batch)}
        )
    manifest = {
        "version": 1,
        "split": "TRAIN",
        "inputs": HASHES,
        "turns": len(rows),
        "questions": len({r["question_id"] for r in rows.values()}),
        "lanes": Counter(lanes.values()),
        "appearances": appearances,
        "batches": batches,
        "fresh": {
            "seed": SEED,
            "file": "fresh-50/blind.json",
            "sha256": save(ROOT / "fresh-50/blind.json", sample),
            "lanes": Counter(lanes[k] for k in sample),
        },
    }
    print(
        save(ROOT / "manifest.json", manifest),
        manifest["turns"],
        manifest["questions"],
        manifest["fresh"],
    )


if __name__ == "__main__":
    main()
