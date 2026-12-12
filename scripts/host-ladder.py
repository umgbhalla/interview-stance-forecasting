"""Reproduce the full TRAIN C9 ladder using the #4756 input and prediction pins."""

import argparse
import json
from pathlib import Path

import pandas as pd

from decode_predict.host_eval import load_train, sha
from decode_predict.host_report import write_track

ANCHOR = "feb6d83493b5148e69dcf81fd347033e7f77b11ef842b9992c64b96b146494e3"
CHECKPOINT = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=Path("data/raw/ben-affleck/host_inputs.parquet")
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"),
    )
    parser.add_argument("--out", type=Path, default=Path("runs/host-ladder"))
    args = parser.parse_args()
    frozen = Path("runs/host-primary")
    registration = frozen / "registration.json"
    if (
        sha(registration) != ANCHOR
        or sha(args.checkpoint) != CHECKPOINT
        or args.out.resolve().is_relative_to(frozen.resolve())
    ):
        raise ValueError(
            "Require original registration, v2 checkpoint and separate output"
        )
    pins = json.loads(registration.read_text())
    tables = Path("data/derived/ben-affleck")
    audit = Path("configs/audits/ben-affleck.yaml")
    if sha(audit) != "2803e0b497357180d89acb27adc0e00ef834eb85acbcec50c61bf3465cdf89d3":
        raise ValueError("Audit exclusions changed")
    for name, digest in pins["data"].items():
        if name == "ben-affleck.yaml":  # Subject config is unused by this replay.
            continue
        if name == "audit-design-train-host-v1.csv":
            # The original registration predates the separate membership file.
            # Pin the identical ID set without opening the sampling design.
            name = "audit-eligible-train-host-v1.csv"
            digest = "88bc70d4fb9a7ee17a8afb7cd8597680f10105b9c0f6caa3579cf940db1770e1"
        path = args.inputs if name == "host_inputs.parquet" else tables / name
        if sha(path) != digest:
            raise ValueError(f"Input changed: {name}")
    rows = load_train(args.inputs, tables, audit)
    features = pd.read_parquet(tables / "host_features.parquet")
    if set(features.question_id) != set(rows.question_id):
        raise ValueError("Feature scope changed")
    rows = rows.merge(features, on="question_id", validate="many_to_one")
    sections = [
        "# C9 TRAIN outer estimates on #4756\n\nProvisional labels. The frozen selection is unchanged. B2 uses dated Democratic platforms for Ben Affleck and abstains outside matched policies. Paired 95% intervals resample whole episodes 1,000 times. See docs/host-eval.md for methods."
    ]
    for track, subset in [
        ("publisher", rows.loc[rows.attribution_method == "publisher_label"]),
        ("inclusive", rows),
    ]:
        target = args.out / track
        old = frozen / track / "predictions.csv"
        if sha(old) != pins[track]["prediction_sha256"]:
            raise ValueError("Changed reference predictions")
        sections.append(
            write_track(
                subset.reset_index(drop=True), target, checkpoint=args.checkpoint
            )
        )
        forecasts = pd.read_csv(target / "predictions.csv")
        ref = pd.read_csv(old)
        keys = ["model", "source_id"]
        cols = [
            "question_id",
            "episode_id",
            "fold",
            "fit_end",
            "sign",
            "weight",
            "p_neg",
            "p_zero",
            "p_pos",
            "pred_sign",
            "pred_stance",
        ]
        pd.testing.assert_frame_equal(
            ref.set_index(keys)[cols].sort_index(),
            forecasts[forecasts.model.isin(ref.model)]
            .set_index(keys)[cols]
            .sort_index(),
            atol=1e-12,
            rtol=1e-12,
        )
    (args.out / "README.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
