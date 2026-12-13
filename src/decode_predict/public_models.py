"""Stage the two public v2 model files from pinned aggregate reports only."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from .framing import FIELDS, KEYS
from .occasion import OCCASIONS

REPORTS = Path("reports")
PINS = {
    "train/framing/ask-p11.json": "e49cde1cd2000df2faac3aca5f31191d8a856d00000ae65a9ce08a38dc475384",
    "train/framing/receipt.json": "33ef9bae3da6d25465f057328fdcdc40c05b645600292a9966030004a1d2fe43",
    "train/framing/scores.csv": "a46045a3f6a36f52d8baf64a36114eb43a04d148964278fb31cae5ff7cf17fe8",
    "prereg/W_C.md": "51bd93424f4626a27976abb5566440d67464ebf490fe889513c0125d4ecabbfc",
    "terminal/result.json": "43ace5a381ffe1f06039fec4b1e4c2e9d24d90760df9596f3bfa7d4d2dcf14b5",
    "secondary/p7/results.json": "305354cdf0adff1d0cef90ac33b9e6e9daa11bb7ecaf3c945620530b2c482534",
    "exploratory/p8/exploratory.json": "32b97c9a9717d82e623e52dd637f9f807a49125f880994a8b144fac0054b3390",
}
METRICS = ("log_loss", "brier", "ece")
TRAIN = {"P0.uniform", "P0.prior", "P0.persistence", "P7a", "P7b"} | {
    f"P{i}" for i in range(1, 13) if i != 7
}


def public_state(state):
    cells = state["cells"]
    if set(state) != {"alpha", "system", "cells"} or len(cells) != 206:
        raise ValueError("Unexpected state")
    for c in cells:
        if (
            set(c) != set(KEYS)
            or any(c[k] not in v for k, v in FIELDS.items())
            or c["occasion"] not in OCCASIONS
            or not re.fullmatch(r"[AEPS][0-9]{2}(?:\.[0-9]+)?|missing", c["leaf"])
            or c["parent"] != c["leaf"].split(".")[0]
        ):
            raise ValueError("Invalid P11 cell")
    if len(state["system"]) != len(cells) or any(
        len(row) != len(cells)
        or not all(type(v) in (float, int) and math.isfinite(v) for v in row)
        for row in [state["alpha"], *state["system"]]
    ):
        raise ValueError("Invalid numeric state")
    return {**state, "receipt_sha256": PINS["train/framing/receipt.json"]}


def metrics(row):
    return {key: float(row[key]) for key in METRICS}


def models(files):
    train = {}
    for row in csv.DictReader(files["train/framing/scores.csv"].decode().splitlines()):
        key = row["path"]
        if row["fold"] != "pooled" or key not in TRAIN:
            continue
        if key in train:
            raise ValueError("Duplicate TRAIN score")
        if key == "P5":
            if any(row[k] for k in METRICS):
                raise ValueError("Unexpected P5 score")
            train[key] = {
                "status": "no_verified_shared_items",
                **dict.fromkeys(METRICS),
            }
        else:
            train[key] = metrics(row)
    if train.keys() != TRAIN:
        raise ValueError("Incomplete TRAIN scoreboard")
    primary = json.loads(files["terminal/result.json"])["scores"]
    extra = {
        "P7a": json.loads(files["secondary/p7/results.json"]),
        "P8": json.loads(files["exploratory/p8/exploratory.json"]),
    }
    sealed = {}
    for window in ["W_A", "W_B", "pooled"]:
        base = primary[window]
        counts = {k: int(base[k]) for k in ("questions", "appearances", "stances")}
        for result in extra.values():
            if any(result[window][k] != v for k, v in counts.items()):
                raise ValueError("Sealed cohort mismatch")
        sealed[window] = {
            **counts,
            "M0": {"label": "primary", "path": "P0.uniform", **metrics(base["M0"])},
            "M1": {"label": "primary", "path": "P3", **metrics(base["M1"])},
            "P7a": {"label": "secondary", **metrics(extra["P7a"][window])},
            "P8": {"label": "exploratory", **metrics(extra["P8"][window])},
        }
    return {
        "train": {"cohort": 5307, "pooled": train},
        "sealed": sealed,
        "W_C_prereg_sha256": PINS["prereg/W_C.md"],
    }


def stage(out):
    files = {name: (REPORTS / name).read_bytes() for name in PINS}
    for name, raw in files.items():
        if hashlib.sha256(raw).hexdigest() != PINS[name]:
            raise ValueError(f"Changed input {name}")
    payload = {
        "p11-state.json": public_state(json.loads(files["train/framing/ask-p11.json"])),
        "models.json": models(files),
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, data in payload.items():
        raw = (
            json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode()
        (out / name).write_bytes(raw)
        print(name, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
