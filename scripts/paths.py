"""Run the registered synthetic replay or pinned DEV support audit."""

import argparse
from pathlib import Path

from decode_predict.path_report import load_dev, report, synthetic

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["synthetic", "dev"])
for arg in ["labels", "features", "context", "out"]:
    parser.add_argument("--" + arg, type=Path)
args = parser.parse_args()
root = Path("runs/paths")
if args.mode == "dev":
    if not all([args.labels, args.features, args.context]):
        parser.error("DEV requires --labels --features --context")
    rows = load_dev(args.labels, args.features, args.context)
else:
    rows = synthetic()
report(rows, root, args.out or root / args.mode, dev=args.mode == "dev")
