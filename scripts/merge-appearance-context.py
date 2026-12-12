"""Assemble provisional TRAIN metadata before cross-lane alias resolution."""

import argparse
import json
from pathlib import Path

import pandas as pd

from decode_predict.host_eval import sha
from decode_predict.occasion import build_context

PINS = {
    "v1": "aa4b1089b4f9f81b2d94f311f61a587a7272c2cec508402311abade6a1f4c03f",
    "broadcast": "c2296a27361d981081589e454cb1e7c67f286c0cabf22b08a476234b95acb184",
    "print": "b1185680c0fd176e07414ee1c8ad3f18e8229c8c34260bfd1779cb06e1737352",
    "gov": "80c2ce8837a033b07319d00ffba3625858ebc02219cd17f0c02202e01a6d526a",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path("data/derived/ben-affleck"))
    tables = parser.parse_args().tables
    root = tables / "ingest-v2"
    path = root / "freeze-01/registry.json"
    if sha(path) != "105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03":
        raise ValueError("expected freeze 01")
    registry = json.loads(path.read_bytes())
    approved = pd.DataFrame(registry["candidates"]).set_index(
        "id", verify_integrity=True
    )
    frames = []
    for lane, digest in PINS.items():
        path = (tables if lane == "v1" else root / lane) / "appearance_context.parquet"
        if sha(path) != digest:
            raise ValueError(f"unregistered context in {lane}")
        frame = pd.read_parquet(path)
        ids = frame.appearance_id
        if (
            not ids.isin(registry["train"]).all()
            or ids.isin(registry["held_out_v2"]).any()
            or not ids.map(approved.lane).eq(lane).all()
            or not ids.map(approved.date).eq(frame.date).all()
        ):
            raise ValueError("unapproved appearance or date")
        releases = (
            frame[["project_promoted", "release_date", "release_source"]]
            .dropna(subset=["project_promoted"])
            .drop_duplicates()
        )
        coding = frame.drop(
            columns=[
                "date",
                "release_date",
                "release_source",
                "days_to_release",
                "days_since_trigger",
                "promotional",
            ]
        )
        clean = build_context(frame, coding, releases)
        reported = frame.set_index("appearance_id").promotional
        frames.append(
            clean.assign(
                lane=lane, reported_promotional=clean.appearance_id.map(reported)
            )
        )
    result = pd.concat(frames, ignore_index=True)
    if not result.appearance_id.is_unique:
        raise ValueError("duplicate context IDs")
    aliases_path = root / "gov/verified_hearing_aliases.csv"
    if (
        sha(aliases_path)
        != "a65d713061898a2a52e8c523165d7be462a0d82acbed30e410aa19a2aec6ba51"
    ):
        raise ValueError("unverified hearing aliases")
    aliases = pd.read_csv(aliases_path)
    indexed = result.set_index("appearance_id")
    for alias in aliases.itertuples():
        if (
            indexed.at[alias.episode_id, "lane"] != "v1"
            or indexed.at[alias.appearance_id, "lane"] != "gov"
            or indexed.at[alias.episode_id, "date"] != alias.date_v1
            or indexed.at[alias.appearance_id, "date"] != alias.date_v2
        ):
            raise ValueError("hearing alias mismatch")
    result = result[~result.appearance_id.isin(aliases.episode_id)].reset_index(
        drop=True
    )
    result["legacy_alias"] = result.appearance_id.map(
        aliases.set_index("appearance_id").episode_id
    )
    print(pd.crosstab(result.occasion, result.lane))
    print(
        "Promotion recodes",
        result.loc[
            result.promotional != result.reported_promotional, "appearance_id"
        ].tolist(),
    )
    out = root / "appearance_context_hearing_dedup.parquet"
    result.to_parquet(out, index=False)
    print(out, sha(out))


if __name__ == "__main__":
    main()
