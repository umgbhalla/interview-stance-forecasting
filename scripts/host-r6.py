"""Offline stage-2 development ladder. Reads only the registered TRAIN tables."""

import argparse
from pathlib import Path

import pandas as pd

from decode_predict.host_eval import sha
from decode_predict.r6 import evaluate_track, load_r6
from decode_predict.risk import write_risk_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/2026-12-12-dp-tab-r6"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"),
    )
    args = parser.parse_args()
    if (
        sha(args.checkpoint)
        != "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"
    ):
        raise ValueError("Expected the registered TabPFN v2 checkpoint")
    rows, tours = load_r6(
        Path("data/raw/ben-affleck"), Path("data/derived/ben-affleck")
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "README.md").write_text(
        "# Ben Affleck R6 TRAIN diagnostics only\n\n"
        "Recall failed in #4973. No candidate ranking, promotion or held-out inference. "
        "See docs/next-stage.md for scope and limitations.\n"
    )
    for name, subset in [
        ("publisher", rows.loc[rows.attribution_method == "publisher_label"]),
        ("inclusive", rows),
    ]:
        target = args.out / name
        pred, scores, external = evaluate_track(
            subset.reset_index(drop=True), tours, args.checkpoint
        )
        write_risk_report(pred, target)
        paths = pred.loc[
            pred.rung == "B4", ["model", "fold", "question_id", "rule_path"]
        ].drop_duplicates()
        if paths.rule_path.isna().any() or len(paths) != 4 * pred.question_id.nunique():
            raise ValueError("Missing B4 path")
        calls = pd.concat([pred, external], ignore_index=True)
        abstentions = calls.loc[
            calls.pred_sign == 3, ["model", "fold", "question_id", "abstention_reason"]
        ].drop_duplicates()
        for file, frame in [
            ("predictions", pred),
            ("scores", scores),
            ("camp-line", external),
            ("abstentions", abstentions),
            ("rule-paths", paths),
        ]:
            frame.to_csv(target / f"{file}.csv", index=False)
        print(
            name,
            len(subset),
            pred.question_id.nunique(),
            pred.episode_id.nunique(),
            pred.tour_id.nunique(),
        )


if __name__ == "__main__":
    main()
