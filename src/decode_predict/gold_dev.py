"""Pinned TRAIN Gold100 passage split. Expose DEV only."""

import csv
import json
from hashlib import sha256
from pathlib import Path

SEED = "dp-labels-20261212"
MANIFEST = Path("configs/audits/gold100-split.csv")
BASE = Path("data/derived/ben-affleck")


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"changed input {path}")
    return data.decode().splitlines(True)


def partition(ids, neutral):
    if len(ids) != 100 or len(neutral) != 2 or not neutral <= ids:
        raise ValueError("unexpected passage strata")
    dev = set()
    for group in (neutral, ids - neutral):
        ordered = sorted(group, key=lambda k: sha256(f"{SEED}|{k}".encode()).digest())
        dev.update(ordered[: len(group) // 2])
    return "source_id,split\n" + "".join(
        f"{k},{'dev' if k in dev else 'test'}\n" for k in sorted(ids)
    )


def inputs():
    split = json.loads(
        "".join(
            checked(
                BASE / "splits.json",
                "61cc1b5634c3cb9bad04babd3207efeefd567a39e7f2265603f4fd819c4d0e04",
            )
        )
    )
    rows = list(
        csv.DictReader(
            checked(
                Path("data/raw/ben-affleck/gold100-passages.csv"),
                "6aba8fad6e214e10f3e2ae688320cfb0bc4addfaf1f94f304dda7131b3dd9c28",
            )
        )
    )
    gold = list(
        csv.DictReader(
            checked(
                BASE / "gold100-graded.csv",
                "f6743f9846e5f74be80c6f6240a71fdb2fa6709ca747028b59dc0eccb6c5703c",
            )
        )
    )
    if not {r["episode_id"] for r in rows + gold} <= set(split["train"]) - set(
        split["held_out"]
    ):
        raise ValueError("outside TRAIN")
    ids = {r["source_id"] for r in rows}
    if ids != {r["source_id"] for r in gold}:
        raise ValueError("unpaired gold")
    return (
        rows,
        gold,
        partition(ids, {r["source_id"] for r in gold if r["sign"] == "0"}),
    )


if __name__ == "__main__":
    MANIFEST.write_text(inputs()[2])


def dev_inputs():
    manifest = checked(
        MANIFEST, "e2423bccd6b06b569b778cfa8a8fb0b96ea2465f0df03b6ae37aa897f5a6bb0d"
    )
    rows, gold, expected = inputs()
    if "".join(manifest) != expected:
        raise ValueError("split drift")
    ids = {r["source_id"] for r in csv.DictReader(manifest) if r["split"] == "dev"}
    return {r["source_id"]: r for r in rows if r["source_id"] in ids}, [
        r for r in gold if r["source_id"] in ids and r["sign"]
    ]
