"""Stage the reviewed TRAIN projection locally. No Hub writes or model calls."""

import csv
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from .dynamic_paths import _kernel
from .host_topic_agreement import BANK, index, pinned

REGISTRATION = "91ac73b9ad015941a5ad9d8f54f9f68819d1114e"
FIT = "d3fd3ad010d1d5d2590441d477cdc57d9ee696631b1880be68a87497ea0aa626"
IDS = ["stance_id", "source_id", "question_id", "episode_id", "appearance_id"]
FIELDS = [*IDS, "date", "sign", "topic_code"]
ROOT = Path("runs")
STATE = "11d0e64e7b0e0035b67dca5bc5ca6dd5a7046ca9c2ff05f5ea5b93c248b4d2b7"


def project(frame, hosts, bank):
    rows = frame.loc[frame.model_eligible, FIELDS + ["split"]].copy()
    if rows.isna().any().any() or not rows.split.eq("train").all():
        raise ValueError("Incomplete or non-TRAIN labels")
    if not rows.stance_id.is_unique or not rows.sign.isin([-1, 0, 1]).all():
        raise ValueError("Invalid stance or sign")
    for col in IDS:
        if not rows[col].str.fullmatch(r"[A-Za-z0-9_.:-]{1,40}").all():
            raise ValueError("Invalid ID")
    if not rows.date.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
        raise ValueError("Invalid date")
    if (
        not rows.topic_code.isin(bank).all()
        or rows.topic_code.str.startswith(("X", "N01")).any()
    ):
        raise ValueError("Invalid answer topic")
    codes = index(hosts, rows.question_id, bank)
    rows["host_topic_code"] = rows.question_id.map(codes)
    rows["host_parent_code"] = rows.host_topic_code.map(bank)
    return rows[[*FIELDS, "host_topic_code", "host_parent_code"]].rename(
        columns={"topic_code": "answer_topic_code"}
    )


def verify_state(raw, expected):
    """Verify the TRAIN state without fitting the model or generating predictions."""
    state = json.loads(raw)
    if (
        set(state) != {"cells", "alpha", "mass", "outcomes", "system", "last_date"}
        or state["last_date"] != "2024-11-13"
    ):
        raise ValueError("Unexpected P3 state fields or date")
    cells = pd.DataFrame(state["cells"])
    if (
        set(cells) != {"parent", "leaf", "occasion"}
        or cells.isna().any().any()
        or cells.duplicated().any()
    ):
        raise ValueError("Invalid P3 cells")
    kernel, _ = _kernel(cells, cells, walk=False)
    arrays = {k: state[k] for k in ("alpha", "mass", "outcomes", "system")}
    arrays["kernel"] = kernel.tolist()
    actual = {
        name: sha256(
            json.dumps(a, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        for name, a in arrays.items()
    }
    if {"cells": len(cells), **actual} != expected:
        raise ValueError("P3 state differs from registration")


def stage(out, state_path=Path("reports/terminal/p3-state.json")):
    fit = json.loads(pinned(Path("reports/prereg/train-fit.json"), FIT))
    raw = pinned(state_path, STATE)
    verify_state(raw, fit["M1"]["state"])
    inputs = fit["inputs"]
    bank = {
        r["id"]: r["parent"] or r["id"]
        for r in csv.DictReader(
            pinned(Path("research/topic_bank.csv"), BANK).decode().splitlines()
        )
    }

    labels = BytesIO(
        pinned(ROOT / "label-scale/labels-v1.parquet", inputs["labels-v1.parquet"])
    )
    rows = project(
        pd.read_parquet(labels, columns=[*FIELDS, "split", "model_eligible"]),
        json.loads(pinned(ROOT / "host-topic/final.json", inputs["final.json"])),
        bank,
    )
    if (len(rows), rows.question_id.nunique(), rows.sign.value_counts().to_dict()) != (
        670,
        347,
        {-1: 224, 0: 15, 1: 431},
    ):
        raise ValueError("Unexpected release cohort")
    if any(
        len(str(value)) > 40 for row in rows.itertuples(index=False) for value in row
    ):
        raise ValueError("Public CSV field exceeds 40 characters")
    out.mkdir(parents=True, exist_ok=False)
    (out / "p3-state.json").write_bytes(raw)
    rows.to_csv(out / "labels-train.csv", index=False, lineterminator="\n")
    (out / "README.md").write_bytes(Path("docs/model-card-v1.md").read_bytes())
    refs = {
        "repository": "https://github.com/umgbhalla/interview-stance-forecasting",
        "registration": REGISTRATION,
        "fit_receipt_sha256": FIT,
        "p3_state_sha256": STATE,
        "registration_files": [
            "reports/prereg/README.md",
            "reports/prereg/train-fit.json",
            "reports/prereg/refit.py",
        ],
        "model_commit": "af3cbae8eb06ff5de3c467220371ec37557868f3",
        "model_files": [
            "src/decode_predict/dynamic_paths.py",
            "src/decode_predict/negativity.py",
            "src/decode_predict/topic_replay.py",
            "src/decode_predict/v1_merge.py",
            "research/topic_bank.csv",
        ],
        "input_sha256": {
            name: inputs[name]
            for name in (
                "labels-v1.parquet",
                "final.json",
                "occasion-v1.parquet",
                "occasion-v1-episodes.parquet",
            )
        },
        "bank_sha256": BANK,
    }
    for name, obj in [("code-refs.json", refs), ("p3-fit-receipt.json", fit["M1"])]:
        (out / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    checks = "".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(out.iterdir())
    )
    (out / "SHA256SUMS").write_text(checks)
    print(checks, end="")


if __name__ == "__main__":
    stage(ROOT / "public-review-p3")
