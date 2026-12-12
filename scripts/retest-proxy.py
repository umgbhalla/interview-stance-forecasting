"""Reproduce the historical TRAIN quote-similarity screen, without provider calls."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from decode_predict.corroboration import agreement_interval
from decode_predict.host_eval import sha
from decode_predict.score import cluster_weights


def summarize(pairs):
    if pairs.empty:
        raise ValueError("No pairs")
    same = pairs.early.eq(pairs.late).to_numpy()
    agreement = same.mean()
    chance = sum(
        (pairs.early == s).mean() * (pairs.late == s).mean() for s in (-1, 0, 1)
    )
    kappa = (agreement - chance) / (1 - chance) if chance < 1 else None
    w = cluster_weights(pairs.tour_id, draws=1000, seed=0)
    print(pairs.groupby("tour_id").size().to_dict())
    print("agreements", int(same.sum()), "pairs", len(same), "kappa", kappa)
    print("Wilson", agreement_interval(int(same.sum()), len(same)))
    if pairs.tour_id.nunique() > 1:
        print("tour bootstrap", np.quantile((w @ same) / w.sum(axis=1), [0.025, 0.975]))


def archived_intervals(root, tours):
    from decode_predict.next_stage import comparisons

    manifest = root / "registration.json"
    if (
        sha(manifest)
        != "feb6d83493b5148e69dcf81fd347033e7f77b11ef842b9992c64b96b146494e3"
    ):
        raise ValueError("Expected #4756 registration")
    pins = json.loads(manifest.read_text())
    mapping = pd.read_csv(tours).set_index("episode_id", verify_integrity=True).tour_id
    for track in ("publisher", "inclusive"):
        path = root / track / "predictions.csv"
        if sha(path) != pins[track]["prediction_sha256"]:
            raise ValueError("Archived forecasts changed")
        p = pd.read_csv(path)
        p["tour_id"] = p.episode_id.map(mapping)
        if p.tour_id.isna().any():
            raise ValueError("Unmapped episode")
        scores = comparisons(p)
        print(track)
        print(
            scores[
                (scores.model == "logistic") & scores.metric.isin(["log_loss", "brier"])
            ].to_string(index=False)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables", type=Path, default=Path("runs/extended/ben-affleck")
    )
    parser.add_argument("--forecasts", type=Path, default=Path("runs/host-primary"))
    args = parser.parse_args()
    root = args.tables
    os.environ["HF_HUB_OFFLINE"] = "1"
    from decode_predict.transform.tables import embed

    tours = Path("configs/tours/ben-affleck.csv")
    split = root / "splits.json"
    t1 = root / "t1.parquet"
    if (
        sha(split) != "61cc1b5634c3cb9bad04babd3207efeefd567a39e7f2265603f4fd819c4d0e04"
        or sha(tours)
        != "49df5b674af06f139b9dcfc1ffc39bbe2153cc41ad8f5871e251643726505e39"
        or sha(t1) != "fa11f83202712f1974584100b12fc94453082b640fe88332d44a66534b5b26d9"
    ):
        raise ValueError("Expected archived TRAIN inputs and tour membership")
    ids = set(json.loads(split.read_bytes())["train"])
    if not set(pd.read_parquet(t1, columns=["episode_id"]).episode_id) <= ids:
        raise ValueError("Unexpected episode")
    d = pd.read_parquet(t1, columns=["episode_id", "date", "quote", "stance"])
    # TSP-1 episodes from §2.1 have no target speaker.
    d = d[~d.episode_id.isin(["p4", "p17"])].merge(
        pd.read_csv(tours), on="episode_id", validate="many_to_one"
    )
    d = d.sort_values("date", kind="stable").reset_index(drop=True)
    vectors = embed(d.quote.tolist())
    a, b = np.triu_indices(len(d), 1)
    early = d.iloc[a].reset_index(drop=True)
    late = d.iloc[b].reset_index(drop=True)
    keep = (
        early.tour_id.eq(late.tour_id)
        & early.episode_id.ne(late.episode_id)
        & ((vectors @ vectors.T)[a, b] >= 0.70)
    )
    pairs = pd.DataFrame(
        {
            "tour_id": early.tour_id,
            "early": np.sign(early.stance),
            "late": np.sign(late.stance),
            "days": (pd.to_datetime(late.date) - pd.to_datetime(early.date)).dt.days,
        }
    ).loc[keep]
    print("All cross-episode quote matches")
    summarize(pairs)
    print("Distinct dates within 60 days")
    summarize(pairs[pairs.days.between(1, 60)])
    archived_intervals(args.forecasts, tours)


if __name__ == "__main__":
    main()
