"""Produce a metadata plan and a synthetic replay. Never read real outcomes."""

import argparse
import json
from pathlib import Path

from decode_predict.dynamic_paths import p3, p4

from decode_predict.origins import schedule
from decode_predict.path_report import configs
from decode_predict.rolling import evaluate, evaluate_v1, fixture

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--registry", type=Path, required=True)
parser.add_argument(
    "--original", type=Path, default=Path("data/derived/ben-affleck/splits.json")
)
parser.add_argument("--out", type=Path, default=Path("runs/paths/rolling"))
parser.add_argument(
    "--v1", action="store_true", help="Include synthetic weak-only sensitivity"
)
args = parser.parse_args()
plan = schedule(args.registry, args.original)
rows = fixture()
runner = evaluate
if args.v1:
    rows["confidence"] = "strong"
    rows.loc[rows.source_id.str.endswith(("-1", "-1-0")), "confidence"] = "weak"
    runner = evaluate_v1
scores, oof, events, risk, cold = runner(
    rows, configs(Path("runs/paths")), {"P3": p3, "P4": p4}, simulate=True
)
args.out.mkdir(parents=True, exist_ok=False)
for name, table in [
    ("scoreboard", scores),
    ("predictions", oof),
    ("risk-coverage", risk),
    ("cold-start", cold),
]:
    table.to_csv(args.out / f"synthetic-{name}.csv", index=False)
for name, obj in [("schedule", plan), ("synthetic-decisions", events)]:
    (args.out / f"{name}.json").write_text(
        json.dumps(obj, sort_keys=True, indent=2) + "\n"
    )
