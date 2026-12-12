"""Recreate the TRAIN-only #5309 receipt from the archived b8c9900 package."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from decode_predict.topic_replay import BANK, CROSSWALK, assign_topics, codes

from decode_predict import dynamic_paths as dyn
from decode_predict import paths
from decode_predict.host_eval import sha
from decode_predict.path_report import configs
from decode_predict.v1_run import HASHES, load

BASE = "b8c9900d76cd8816e94499fc1e2004388f11bc7b"
TOPICS = "c4de0193bc117bcafc5c2dd203ecc1c4dcbf3dba11cf46052e3a52b18f33f52b"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def main(scale, folder, topics):
    bankfile = Path("research/topic_bank.csv")
    occasion = folder / "occasion-v1.parquet"
    cross = folder / "occasion-v1-episodes.parquet"
    if (
        sha(topics) != TOPICS
        or sha(bankfile) != BANK
        or sha(cross) != CROSSWALK
        or sha(occasion) != HASHES[occasion.name]
    ):
        raise ValueError("TRAIN feature digest mismatch")
    bank = {
        r.id: r.parent or r.id
        for r in pd.read_csv(bankfile, keep_default_na=False).itertuples()
    }
    rows = load(
        scale,
        occasion,
        Path("data/raw/ben-affleck/host_inputs_v3.parquet"),
        Path("data/derived/ben-affleck/audit-eligible-train-host-v1.csv"),
    )
    keys = ["episode_id", "appearance_id", "date"]
    ids = pd.read_parquet(
        scale / "labels-v1.parquet", columns=[*keys, "question_id", "model_eligible"]
    )
    ids = ids.loc[ids.model_eligible]
    lookup = pd.read_parquet(cross)
    if (
        len(ids.merge(lookup, on=keys, validate="many_to_one")) != 670
        or len(lookup.merge(pd.read_parquet(occasion), validate="many_to_one")) != 44
    ):
        raise ValueError("Changed occasion mapping")
    final = codes(json.loads(topics.read_text()), bank, ids.question_id)
    rows = assign_topics(rows, final)
    paths.check(rows)
    if (len(rows), rows.question_id.nunique(), rows.episode_id.nunique()) != (
        654,
        336,
        41,
    ):
        raise ValueError("Changed TRAIN support")
    # An isolated, fabricated row triggers the original outer loop once with
    # every real TRAIN row in the fit prefix. Its dummy label cannot enter fit.
    probe = rows.iloc[:1].copy()
    for name in ["source_id", "question_id", "episode_id", "appearance_id", "tour_id"]:
        probe[name] = "synthetic-probe"
    probe = probe.assign(date="2099-01-01", weight=1.0, sign=0)
    frame = pd.concat([rows, probe], ignore_index=True)
    cfg = configs(Path("runs/paths"))
    forecast, events = paths.nested(
        frame, cfg, {"P3": dyn.p3, "P4": dyn.p4}, starts=["2099-01-01"], pooled=True
    )
    (event,) = events
    # Capture the deterministic posterior state from the unmodified solver.
    state = {}
    solve = dyn.HierarchicalNegativity._laplace

    def capture(k, y, weights):
        result = solve(k, y, weights)
        for name, array in zip(
            ["kernel", "outcomes", "mass", "alpha", "system"],
            [k, y, weights, *result[1:]],
            strict=True,
        ):
            state[name] = digest(array.tolist())
        state["cells"] = len(y)
        return result

    with patch.object(dyn.HierarchicalNegativity, "_laplace", staticmethod(capture)):
        value = dyn.p3(rows[paths.FIT], probe[paths.QUERY])
    np.testing.assert_array_equal(
        value, forecast.loc[forecast.path.eq("P3"), "p_neg"].to_numpy()
    )
    source = Path(paths.__file__).parent
    files = [
        source / f"{name}.py"
        for name in [
            "cv",
            "paths",
            "score",
            "dynamic_paths",
            "drift",
            "negativity",
            "v1_run",
            "topic_replay",
            "path_report",
            "stance_train",
            "origins",
            "rolling",
            "ingest_registry",
        ]
    ]
    files.extend(
        [
            source / "transform/tables.py",
            Path("uv.lock"),
            Path(__file__),
            *Path("runs/paths").glob("p[0-6].json"),
        ]
    )
    train = digest(rows.drop(columns="q_embedding").to_dict("records"))
    return {
        "base_commit": BASE,
        "train": {
            "answers": len(rows),
            "questions": rows.question_id.nunique(),
            "appearances": rows.episode_id.nunique(),
            "row_digest": train,
            "embeddings": digest(np.stack(rows.q_embedding).tolist()),
        },
        "inputs": {
            **HASHES,
            "final.json": TOPICS,
            "topic_bank.csv": BANK,
            "occasion-v1-episodes.parquet": CROSSWALK,
        },
        "code_and_configs": {p.name: sha(p) for p in files},
        "M0": event,
        "M1": {"model": "P3", "state": state},
        "sealed_rows_read": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["scale", "folder", "topics"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(main(**vars(parser.parse_args())), sort_keys=True, indent=2))
