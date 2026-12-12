"""Build #4530 TRAIN appearance metadata without loading any answer or outcome."""

import argparse
import json
from pathlib import Path

import pandas as pd

from decode_predict.host_eval import sha
from decode_predict.occasion import build_context, mix
from decode_predict.typed_train import PINS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ben-affleck"))
    parser.add_argument("--tables", type=Path, default=Path("data/derived/ben-affleck"))
    args = parser.parse_args()
    tables = args.tables
    inputs = args.raw / "host_inputs_v3.parquet"
    for path, digest in [
        (inputs, PINS[inputs.name]),
        (tables / "splits.json", PINS["splits.json"]),
        (
            tables / "appearances.csv",
            "142768dc8d534e1c0c35d8a6a1295cb32f04a102e889ce32917c294962222ad4",
        ),
        (
            tables / "manifest.csv",
            "d91fd59a7d92705c863f11470e46b7105aa6d44f3213bc5cf12a32f2091c2d83",
        ),
    ]:
        if sha(path) != digest:
            raise ValueError(f"unregistered metadata: {path.name}")
    train = set(json.loads((tables / "splits.json").read_bytes())["train"])
    owners = pd.read_csv(tables / "appearances.csv")
    owners = owners[owners.episode_id.isin(train)]
    dates = pd.read_csv(tables / "manifest.csv", usecols=["id", "date"]).rename(
        columns={"id": "appearance_id"}
    )
    metadata = dates[dates.appearance_id.isin(set(owners.appearance_id) & train)]
    context = build_context(
        metadata,
        pd.read_csv("configs/ben-affleck-situations.csv"),
        pd.read_csv("configs/appearance-releases.csv"),
    )
    questions = pd.read_parquet(inputs, columns=["episode_id", "question_id"])
    print(mix(context, questions, owners))
    out = tables / "appearance_context.parquet"
    context.to_parquet(out, index=False)
    print(out, sha(out))


if __name__ == "__main__":
    main()
