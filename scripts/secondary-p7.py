"""Withdrawn P7 fit. Secondary only, never a registered outcome."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from decode_predict import p7
from decode_predict.secondary import evaluate_secondary, frozen, host_inputs
from decode_predict.terminal_eval import require

ROOT = Path("reports/secondary/p7")


def load_models(train):
    receipt = json.loads(
        frozen(
            ROOT / "history/m2-fit.json",
            "4dabb10d8da446079da445dbdfce9aa0e17fc597fbc59fa3e53b1f1d10854e8f",
        ).read_text()
    )
    frozen(p7.GRID, receipt["grid"])
    frozen(Path(p7.__file__), receipt["code"])
    prefix = p7.Prefix(train)
    require(
        p7.digest(prefix.state()) == receipt["preprocessing"], "Preprocessing mismatch"
    )
    models = []
    for seed, expected in zip(receipt["seeds"], receipt["models"], strict=True):
        raw = (ROOT / "models" / f"{seed}.txt").read_text()
        require(p7.digest(raw) == expected, "Changed booster")
        models.append(p7.lgb.Booster(model_str=raw))
    return prefix, models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["scale", "folder", "topics", "pairing", "release", "context"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        rows = p7.training(args.scale, args.folder, args.topics)
        prefix, models = load_models(rows)
        q, pins = host_inputs(args.pairing, args.release, args.context)
        z = prefix.query(q.assign(episode_id=q.appearance_id))
        prob = np.mean([p7.probability(m, z) for m in models], axis=0)
        evaluate_secondary(rows, q, prob, args.release, pins, Path("runs/secondary-p7"))
