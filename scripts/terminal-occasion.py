"""Freeze the two #5390 metadata tables without reading questions or outcomes."""

import argparse
import json
from pathlib import Path

import pandas as pd

from decode_predict.host_eval import sha
from decode_predict.occasion import build_context

PAIRING = "7dbd4325c3413c1df39176ce842304635a9a24a1ff64d0a06fd0bfc87cd41756"
REGISTRY = "105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03"
KEYS = ["appearance_id", "date"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/terminal-occasion"))
    args = parser.parse_args()
    if sha(args.manifest) != PAIRING or sha(args.registry) != REGISTRY:
        raise ValueError("unregistered metadata")
    registry = json.loads(args.registry.read_bytes())
    dates = {r["id"]: r["date"] for r in registry["candidates"]}
    coverage = json.loads(args.manifest.read_bytes())["coverage"]
    if len(coverage) != 31 or {r["episode_id"] for r in coverage} != set(
        registry["held_out_v2"]
    ):
        raise ValueError("incomplete ledger")
    rows = pd.DataFrame(
        [
            {k: r[k] for k in ["episode_id", *KEYS, "window"]}
            for r in coverage
            if r["status"] == "paired"
        ]
    )
    if (
        rows.isna().any().any()
        or not rows.episode_id.is_unique
        or not rows.appearance_id.map(dates).eq(rows.date).all()
        or not rows.appearance_id.isin(registry["held_out_v2"]).all()
        or rows.window.value_counts().to_dict() != {"W_A": 3, "W_B": 7}
        or not rows.date.between("2025-04-17", "2025-12-31")
        .eq(rows.window.eq("W_A"))
        .all()
        or rows.date.min() < "2025-04-17"
    ):
        raise ValueError("unexpected paired metadata")
    context = build_context(
        rows[KEYS].drop_duplicates(),
        pd.read_csv("configs/terminal-occasions.csv"),
        pd.read_csv("configs/terminal-releases.csv"),
    )
    features = context[[*KEYS, "occasion", "medium", "host_stance_prior"]]
    view = rows.drop(columns="window").merge(
        features, on=KEYS, how="left", validate="many_to_one"
    )
    if view.isna().any().any():
        raise ValueError("unmapped episode")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame, key in [
        ("occasion-sealed", features, "appearance_id"),
        ("occasion-sealed-episodes", view, "episode_id"),
    ]:
        path = args.out / f"{name}.parquet"
        frame.sort_values(key).to_parquet(path, index=False)
        print(path, len(frame), sha(path))


if __name__ == "__main__":
    main()
