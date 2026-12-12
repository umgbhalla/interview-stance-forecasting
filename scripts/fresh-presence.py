"""Aggregate the 50 TRAIN passages. A panel input must cover all passages."""

import argparse
import csv
import json
from pathlib import Path

from decode_predict.host_eval import sha
from decode_predict.presence import compare, panel_presence

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--panel", type=Path, help="Completed adjudicate_panel.csv")
args = parser.parse_args()
files = {
    k: args.root / f"{k}.json"
    for k in ["coderA_opus", "coderB_sonnet", "opus_v1", "votes1", "votes2", "votes3"]
}
data = {k: json.loads(p.read_text()) for k, p in files.items()}
frozen = json.loads((args.root / "frozen-inputs.json").read_text())
if any(sha(p) != frozen[p.name] for p in files.values()):
    raise ValueError("Fresh inputs changed")
if args.panel:
    files.update(
        panel=args.panel,
        union=args.root / "adjudicate.csv",
        blind=args.root / "blind.json",
    )
    if (
        sha(files["blind"]) != frozen["blind.json"]
        or sha(files["union"])
        != "334f7291c217a9a651e32437d0790bf27c0e8f2ecc24318fff4de95d27930160"
    ):
        raise ValueError("Changed panel source")
    with files["union"].open(newline="") as union, args.panel.open(newline="") as panel:
        data["panel"] = panel_presence(
            json.loads(files["blind"].read_text()),
            list(csv.DictReader(union)),
            list(csv.DictReader(panel)),
        )
if len(data["opus_v1"]) != 50:
    parser.error("Expected fresh-50 TRAIN inputs")
results = compare(data)
results["sha256"] = {k: sha(p) for k, p in files.items()}
print(json.dumps(results, sort_keys=True, indent=2))
