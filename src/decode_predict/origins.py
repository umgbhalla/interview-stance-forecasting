"""Frozen rolling origins. The terminal windows are metadata only."""

import json
from datetime import date
from pathlib import Path

import pandas as pd

from .host_eval import sha
from .ingest_registry import FREEZE_01, V1, partition

TRAIN_STARTS = ("2011-01-01", "2013-01-01", "2016-01-01", "2019-01-01")
SEALED_STARTS = ("2025-04-17", "2026-01-01")
STARTS = TRAIN_STARTS + SEALED_STARTS


def windows(rows, starts):
    """Return every prefix and the next half-open interval, including empty ones."""
    dates = [date.fromisoformat(d) for d in starts]
    if (
        not dates
        or dates != sorted(set(dates))
        or [d.isoformat() for d in dates] != list(starts)
    ):
        raise ValueError("Require increasing ISO cutoffs")
    if not rows.date.is_monotonic_increasing or not rows.split.eq("train").all():
        raise ValueError("Require chronological TRAIN rows")
    for key in ["episode_id", "appearance_id", "question_id"]:
        if key in rows and (
            rows[key].isna().any() or rows.groupby(key).date.nunique().gt(1).any()
        ):
            raise ValueError("An episode, appearance or question crosses dates")
    if (
        "appearance_id" in rows
        and rows.groupby("appearance_id").episode_id.nunique().gt(1).any()
    ):
        raise ValueError("Deduplicate appearances before rolling evaluation")
    for i, start in enumerate(starts):
        fit = rows.loc[rows.date < start]
        valid = rows.loc[rows.date >= start]
        if i + 1 < len(starts):
            valid = valid.loc[valid.date < starts[i + 1]]
        yield fit.reset_index(drop=True), valid.reset_index(drop=True)


def schedule(registry: Path, original: Path):
    """Only metadata is needed to reconcile the two prior evaluation cohorts."""
    if sha(registry) != FREEZE_01 or sha(original) != V1:
        raise ValueError("Split digest mismatch")
    reg = json.loads(registry.read_text())
    prior = set(json.loads(original.read_text())["held_out"])
    if partition(reg["candidates"]) != {
        k: reg[k] for k in ("train", "held_out_v2")
    } or not prior <= set(reg["held_out_v2"]):
        raise ValueError("Unexpected cohort membership")
    rows = pd.DataFrame(reg["candidates"]).sort_values("date")
    result = []
    for i, start in enumerate(STARTS):
        fit = rows.loc[rows.date < start]
        rest = rows.loc[rows.date >= start]
        end = STARTS[i + 1] if i + 1 < len(STARTS) else None
        block = rest if end is None else rest.loc[rest.date < end]
        sealed = start in SEALED_STARTS
        if (
            fit.tour_id.isin(rest.tour_id).any()
            or not block.id.isin(reg["held_out_v2" if sealed else "train"]).all()
        ):
            raise ValueError("Cutoff crosses tour or frozen membership")
        result.append(
            {
                "fold": i + 1,
                "start": start,
                "end_exclusive": end,
                "sealed": sealed,
                "prefix_candidates": len(fit),
                "window_candidates": len(block),
                "original_4530": int(block.id.isin(prior).sum()),
            }
        )
    return {"registry": FREEZE_01, "original": V1, "windows": result}
