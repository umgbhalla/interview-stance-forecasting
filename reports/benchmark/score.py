"""Score one question-level submission against the fixed public benchmark CSVs."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from io import StringIO
from pathlib import Path

PINS = {
    "labels-train.csv": "2f085b59be345abba899f7a80730081899a6bbb404ae3fc422dcf562cc674676",
    "labels-sealed.csv": "d2f8e5b095087ba222a10e733142271dd7d2fce39eb7394bcc28aea332919a98",
    "train-folds.csv": "5f8e035377d9e7c6e8bb9f00fd8dd94474079641729f9ed9f48b3470714e0210",
}


def pinned(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[path.name]:
        raise ValueError(f"Unexpected benchmark bytes for {path.name}")
    return csv.DictReader(StringIO(raw.decode()))


def labels(folder, config):
    if config == "train_folds":
        folds = {
            r["question_id"]: r["fold"]
            for r in pinned(Path(__file__).with_name("train-folds.csv"))
        }
        for r in pinned(folder / "labels-train.csv"):
            key = folds[r["question_id"]]
            if key in ("1", "2", "3", "4"):
                yield key, r
    elif config == "sealed_2026":
        for r in pinned(folder / "labels-sealed.csv"):
            yield r["window"], r
    else:
        raise ValueError("Unknown config")


def submission(file):
    reader = csv.DictReader(file)
    if reader.fieldnames != ["question_id", "p_neg"]:
        raise ValueError("Expected question_id,p_neg")
    pred = {}
    for row in reader:
        q = row["question_id"]
        if not q or q in pred or None in row or not row["p_neg"]:
            raise ValueError("Missing, duplicate or malformed prediction")
        p = float(row["p_neg"])
        if not 0 <= p <= 1:
            raise ValueError("Probabilities must be finite and in [0,1]")
        pred[q] = p
    return pred


def metrics(data, pred):
    total = defaultdict(list)
    appearances = set()
    for row in data:
        total[row["question_id"]].append(int(row["sign"]) == -1)
        appearances.add(row["appearance_id"])
    bins = [0.0] * 10
    losses = []
    briers = []
    for q, ys in total.items():
        p = pred[q]
        y = sum(ys) / len(ys)
        losses.append(
            -y * math.log(max(p, 1e-15)) - (1 - y) * math.log(max(1 - p, 1e-15))
        )
        briers.append(y * (1 - p) ** 2 + (1 - y) * p**2)
        bins[min(9, int(p * 10))] += p - y
    n = len(total)
    return {
        "questions": n,
        "appearances": len(appearances),
        "stances": len(data),
        "log_loss": math.fsum(losses) / n,
        "brier": math.fsum(briers) / n,
        "ece": math.fsum(map(abs, bins)) / n,
    }


def score(records, pred):
    groups = defaultdict(list)
    for window, row in records:
        groups[window].append(row)
        groups["pooled"].append(row)
    if not groups or set(pred) != {r["question_id"] for r in groups["pooled"]}:
        raise ValueError("Prediction IDs must match exactly")
    return {key: metrics(data, pred) for key, data in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", choices=["train_folds", "sealed_2026"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8", newline="") as file:
        pred = submission(file)
    print(
        json.dumps(
            score(labels(args.folder, args.config), pred), indent=2, sort_keys=True
        )
    )
