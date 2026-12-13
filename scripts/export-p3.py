"""Recover registered sufficient statistics using the archived model source."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import pandas as pd

from decode_predict import dynamic_paths as dyn
from decode_predict.host_eval import sha
from decode_predict.topic_replay import assign_topics, codes
from decode_predict.v1_run import load


def export(scale, folder, topics):
    fit = Path("reports/prereg/train-fit.json")
    if sha(fit) != "d3fd3ad010d1d5d2590441d477cdc57d9ee696631b1880be68a87497ea0aa626":
        raise ValueError("Registration changed")
    receipt = json.loads(fit.read_text())
    digest = run_path("reports/prereg/refit.py")["digest"]
    bank = Path("research/topic_bank.csv")
    # The public bank preserves all 83 topic codes and parent mappings.
    if sha(bank) not in {
        receipt["inputs"][bank.name],
        "51ac3eca5b123c83a1ccad17f05f6e50e0d935b204b0c00c3f674540dfd8dad8",
    }:
        raise ValueError("Changed topic bank")
    for path in (
        topics,
        folder / "occasion-v1.parquet",
        folder / "occasion-v1-episodes.parquet",
        scale / "labels-v1.parquet",
    ):
        if sha(path) != receipt["inputs"][path.name]:
            raise ValueError(f"Changed {path.name}")
    rows = load(
        scale,
        folder / "occasion-v1.parquet",
        Path("data/raw/ben-affleck/host_inputs_v3.parquet"),
        Path("data/derived/ben-affleck/audit-eligible-train-host-v1.csv"),
    )
    ids = pd.read_parquet(
        scale / "labels-v1.parquet", columns=["question_id", "model_eligible"]
    )
    mapping = {
        r.id: r.parent or r.id
        for r in pd.read_csv(bank, keep_default_na=False).itertuples()
    }
    rows = assign_topics(
        rows,
        codes(
            json.loads(topics.read_text()),
            mapping,
            ids.loc[ids.model_eligible, "question_id"],
        ),
    )
    if (
        digest(rows.drop(columns="q_embedding").to_dict("records"))
        != receipt["train"]["row_digest"]
    ):
        raise ValueError("TRAIN rows changed")
    design = dyn._design(rows, walk=False).drop(columns="day")
    weight = rows.weight.to_numpy(dtype=float)
    cells = (
        design.assign(mass=weight, negative=weight * rows.sign.lt(0).to_numpy())
        .groupby(list(design), as_index=False)[["mass", "negative"]]
        .sum()
    )
    kernel, _ = dyn._kernel(cells, cells, walk=False)
    mass = cells.mass.to_numpy()
    outcomes = (cells.negative / cells.mass).to_numpy()
    _, alpha, system = dyn.HierarchicalNegativity._laplace(kernel, outcomes, mass)
    state = {
        "alpha": alpha.tolist(),
        "system": system.tolist(),
        "mass": mass.tolist(),
        "outcomes": outcomes.tolist(),
    }
    match = {k: digest(v) for k, v in state.items()}
    if (
        dict(match, kernel=digest(kernel.tolist()), cells=len(cells))
        != receipt["M1"]["state"]
    ):
        raise ValueError("P3 state mismatch")
    state["cells"] = cells[list(design)].to_dict("records")
    state["last_date"] = str(rows.date.max())[:10]
    Path("reports/terminal/p3-state.json").write_text(
        json.dumps(state, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("scale", "folder", "topics"):
        parser.add_argument("--" + arg, type=Path, required=True)
    export(**vars(parser.parse_args()))
