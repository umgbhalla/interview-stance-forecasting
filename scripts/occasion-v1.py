"""Project the verified TRAIN context onto labels-v1 appearance keys (#5239)."""

import argparse
from pathlib import Path

import pandas as pd

from decode_predict.host_eval import sha

KEYS = ["appearance_id", "date"]
FEATURES = ["occasion", "medium", "host_stance_prior"]
LABELS = "399643bda8762812919a34250b2760d2646a0fc8a0dbe71921e9b2797e8a3147"
CONTEXT = "5b25e9882514806b56078d1afbc29073e2707447bedfd291aff655e9db7debbb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--tables", type=Path, default=Path("data/derived/ben-affleck"))
    args = parser.parse_args()
    context = args.tables / "ingest-v2/appearance_context_hearing_dedup.parquet"
    if sha(args.labels) != LABELS or sha(context) != CONTEXT:
        raise ValueError("expected #5239 labels and hearing-deduplicated TRAIN context")
    # Keep all appearances so later eligibility filters cannot change the features.
    rows = pd.read_parquet(
        args.labels, columns=KEYS + ["episode_id", "split", "model_eligible"]
    )
    if not rows.split.eq("train").all() or rows.isna().any().any():
        raise ValueError("expected complete TRAIN identifiers")
    keys = rows[KEYS].drop_duplicates()
    if (
        not keys.appearance_id.is_unique
        or rows.groupby("episode_id").appearance_id.nunique().gt(1).any()
    ):
        raise ValueError("ambiguous appearance or date")
    source = pd.read_parquet(context, columns=KEYS + FEATURES)
    result = keys.merge(source, how="left", on=KEYS, validate="one_to_one")
    if result.isna().any().any():
        raise ValueError("missing context or mismatched date")
    out = args.tables / "occasion-v1.parquet"
    result.sort_values("appearance_id").to_parquet(out, index=False)
    print(rows.episode_id.nunique(), "episodes", len(result), "appearances")
    print(result.occasion.value_counts())
    print(out, sha(out))

    # Two CNN episode IDs share one appearance. Keep appearance_id for grouping.
    episodes = rows.loc[rows.model_eligible, ["episode_id", *KEYS]].drop_duplicates()
    view = episodes.merge(result, on=KEYS, how="left", validate="many_to_one")
    if len(view) != 44 or view.appearance_id.nunique() != 43:
        raise ValueError("unexpected #5239 episode coverage")
    crosswalk = args.tables / "occasion-v1-episodes.parquet"
    view.sort_values("episode_id").to_parquet(crosswalk, index=False)
    print(crosswalk, sha(crosswalk))


if __name__ == "__main__":
    main()
