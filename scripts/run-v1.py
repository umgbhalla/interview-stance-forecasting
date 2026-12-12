"""Offline TRAIN only. Supply the private scale folder and occasion parquet."""

import argparse
import os
from pathlib import Path

from decode_predict.v1_run import load, run

os.environ["HF_HUB_OFFLINE"] = "1"
parser = argparse.ArgumentParser(description=__doc__)
for field in ("scale", "occasion", "out"):
    parser.add_argument("--" + field, type=Path, required=True)
args = parser.parse_args()
rows = load(
    args.scale,
    args.occasion,
    Path("data/raw/ben-affleck/host_inputs_v3.parquet"),
    Path("data/derived/ben-affleck/audit-eligible-train-host-v1.csv"),
)
run(rows, args.out)
