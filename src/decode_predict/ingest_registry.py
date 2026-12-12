"""Freeze candidate metadata before parsing. Never open sealed transcripts."""

import csv
import json
import re
from datetime import date
from hashlib import sha256
from pathlib import Path

CUTOFF = date(2025, 4, 17)
EARLY = date(2025, 1, 1)
FREEZE_01 = "105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03"
V1 = "61cc1b5634c3cb9bad04babd3207efeefd567a39e7f2265603f4fd819c4d0e04"


def partition(rows):
    dates = {r["id"]: date.fromisoformat(r["date"]) for r in rows}
    if not dates or len(dates) != len(rows) or "" in dates:
        raise ValueError("Missing or duplicate source ID")
    late = {r["tour_id"] for r in rows if dates[r["id"]] >= CUTOFF}
    split = {"train": [], "held_out_v2": []}
    for r in sorted(rows, key=lambda x: (x["date"], x["id"])):
        if not r["tour_id"]:
            raise ValueError("Missing tour identity")
        held = r["tour_id"] in late
        if not held and (r["sealed"] or not re.fullmatch("[0-9a-f]{64}", r["sha256"])):
            raise ValueError("Sealed or unhashed TRAIN candidate")
        split["held_out_v2" if held else "train"].append(r["id"])
    return split


def approved_ids(path, lane, manifest, *, expected=FREEZE_01):
    """Verify a lane manifest and return only its approved TRAIN source IDs."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Registry digest mismatch")
    reg = json.loads(raw)
    if (
        reg["cutoff_exclusive"] != CUTOFF.isoformat()
        or reg["original_split_sha256"] != V1
    ):
        raise ValueError("Cutoff or prior split changed")
    if any(reg[k] != v for k, v in partition(reg["candidates"]).items()):
        raise ValueError("Registry membership changed")
    matches = [
        s
        for s in reg["sources"]
        if s["lane"] == lane and s["file"] == f"{lane}/{manifest.name}"
    ]
    if (
        len(matches) != 1
        or sha256(manifest.read_bytes()).hexdigest() != matches[0]["sha256"]
    ):
        raise ValueError("Unregistered manifest")
    train = set(reg["train"])
    return {
        r["id"]
        for r in reg["candidates"]
        if r["file"] == matches[0]["file"] and r["lane"] == lane and r["id"] in train
    }


def freeze(path, payload):
    blob = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(blob)
    if path.read_bytes() != blob:
        raise ValueError("Candidate registry changed. Freeze a new version")
    return sha256(blob).hexdigest()


def build(out, folder, sources):
    original = (out / "splits.json").read_bytes()
    if sha256(original).hexdigest() != V1:
        raise ValueError("Unexpected original split")
    prior = json.loads(original)
    with open("configs/tours/ben-affleck.csv") as f:
        tours = {r["episode_id"]: r["tour_id"] for r in csv.DictReader(f)}
    entries = []
    for src in sources:
        path = folder / src["file"] if src["lane"] != "v1" else out / "manifest.csv"
        if sha256(path.read_bytes()).hexdigest() != src["sha256"]:
            raise ValueError(f"Manifest changed: {src['file']}")
        with path.open() as f:
            for r in csv.DictReader(f):
                k = r["id"]
                day = date.fromisoformat(r["date"])
                old = src["lane"] == "v1"
                if old and prior["sha256"].get(k) != r["sha256"]:
                    raise ValueError("Original episode hash mismatch")
                if not old and not k.startswith(src["lane"] + "-"):
                    raise ValueError("Unexpected lane prefix")
                if not old and EARLY <= day < CUTOFF and not r.get("tour_id"):
                    raise ValueError("Review boundary tour before admission")
                entries.append(
                    {
                        "id": k,
                        "date": r["date"],
                        "lane": src["lane"],
                        "file": src["file"],
                        "sha256": r.get("sha256", ""),
                        "sealed": src["sealed"] or day >= CUTOFF,
                        "tour_id": r.get("tour_id") or tours.get(k) or f"single-{k}",
                    }
                )
    split = partition(entries)
    for entry in entries:
        if entry["id"] in split["held_out_v2"]:
            entry["sealed"] = True
    if not set(prior["held_out"]) <= set(split["held_out_v2"]):
        raise ValueError("Original held-out leaked")
    if not set(prior["train"]) <= set(split["train"]):
        raise ValueError("Original TRAIN tour conflicts with cutoff")
    return {
        "cutoff_exclusive": CUTOFF.isoformat(),
        "original_split_sha256": V1,
        "sources": sources,
        "candidates": entries,
        **split,
    }


if __name__ == "__main__":
    out = Path("data/derived/ben-affleck")
    folder = out / "ingest-v2" / "freeze-01"
    sources = json.loads(Path("configs/ingest-v2-01.json").read_text())
    registry = build(out, folder, sources)
    print(
        freeze(folder / "registry.json", registry),
        len(registry["train"]),
        len(registry["held_out_v2"]),
    )
