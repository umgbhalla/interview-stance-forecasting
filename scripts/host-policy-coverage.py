"""Count C9 B2 eligibility on #4901 TRAIN tags and #4756 question windows."""

import argparse
from pathlib import Path

import pandas as pd

from decode_predict.floor import floor_cv, policy_eligibility
from decode_predict.host_eval import load_train, sha

V3 = "aab7f430a2dfb46613ae64f02deaa694b4cf681928f027fa5ef7b9ae40f8a7ad"
V1 = "9c41bb456f045639d832a6f56147ac860d3cc20a8313267b17fd30248a36a69d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ben-affleck"))
    parser.add_argument("--tables", type=Path, default=Path("data/derived/ben-affleck"))
    args = parser.parse_args()
    v1 = args.raw / "host_inputs.parquet"
    v3 = args.raw / "host_inputs_v3.parquet"
    if sha(v1) != V1 or sha(v3) != V3:
        raise ValueError("expected frozen TRAIN inputs #4681 and #4901")
    keys = ["question_id", "episode_id", "date", "attribution_method"]
    tags = pd.read_parquet(
        v3, columns=keys + ["ref_is_policy", "ref_topic_parent", "ref_topic_leaf"]
    )
    if not tags.question_id.is_unique or set(tags.question_id) != set(
        pd.read_parquet(v1, columns=["question_id"]).question_id
    ):
        raise ValueError("reference question scope changed")
    history = load_train(v1, args.tables, Path("configs/audits/ben-affleck.yaml"))
    rows = history.drop(columns=["masked_question", "topic", "target"]).merge(
        tags, on=keys, how="left", validate="many_to_one"
    )
    if rows.ref_is_policy.isna().any():
        raise ValueError("unmatched reference metadata")
    print(f"TRAIN policy {policy_eligibility(tags).sum()}/{len(tags)}")
    for track, frame in [
        ("publisher", rows[rows.attribution_method == "publisher_label"]),
        ("inclusive", rows),
    ]:
        questions = frame.drop_duplicates("question_id")
        print(
            f"{track} screened policy {policy_eligibility(questions).sum()}/{len(questions)}"
        )
        forecasts = floor_cv(frame)
        camp = forecasts[forecasts.model == "camp-line"].drop_duplicates("question_id")
        for fold, group in camp.groupby("fold"):
            print(
                f"fold {fold} policy {group.policy_eligible.sum()}/{len(group)}, calls {group.pred_sign.ne(3).sum()}"
            )


if __name__ == "__main__":
    main()
