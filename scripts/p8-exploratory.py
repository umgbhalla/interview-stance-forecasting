"""Explicit third look. P7 is read from saved aggregate results only."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from decode_predict import p7, p8
from decode_predict.host_eval import sha
from decode_predict.secondary import evaluate_secondary, frozen, holm, host_inputs
from decode_predict.terminal_eval import require


def main(args):
    recipe = json.loads(Path("reports/exploratory/p8/fit.json").read_text())
    require(sha(p8.__file__) == recipe["code"], "P8 implementation changed")
    train = p7.training(args.scale, args.folder, args.topics)
    model = p8.IdealPoint(train, recipe["text_sd"])
    state = p7.digest(
        [
            a.tolist()
            for a in (
                model.alpha,
                model.system,
                model.pca.components_,
                model.pca.mean_,
                model.scaler.mean_,
                model.scaler.scale_,
            )
        ]
    )
    require(
        state == recipe["state"]
        and model.innovation_variance == recipe["innovation_variance"],
        "P8 state changed",
    )
    p7score = json.loads(
        frozen(
            Path("reports/secondary/p7/results.json"),
            "305354cdf0adff1d0cef90ac33b9e6e9daa11bb7ecaf3c945620530b2c482534",
        ).read_text()
    )
    out = Path("runs/exploratory-p8")
    require(not out.exists(), "P8 already consumed")
    q, pins = host_inputs(args.pairing, args.release, args.context)
    probs = model.predict(q.assign(episode_id=q.appearance_id))
    evaluate_secondary(train, q, probs, args.release, pins, out)
    result = json.loads((out / "results.json").read_text())
    result.pop("holm_vs_M0")
    result["holm_vs_M0"] = holm(
        {
            "P7": p7score["pooled"]["secondary-M0"]["p"],
            "P8": result["pooled"]["secondary-M0"]["p"],
        }
    )
    (out / "exploratory.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["scale", "folder", "topics", "pairing", "release", "context"]:
        parser.add_argument("--" + key, type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args())
