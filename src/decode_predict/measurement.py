"""TRAIN diagnostics on approved item links, evidence grades and outer forecasts."""

from itertools import product

import numpy as np
import pandas as pd

from .retest import NoRetestPairs, cold_start, observations, retest


def _tour_test(deltas):
    """Exchange the two sides within whole tours, testing all three signs jointly."""
    n = len(deltas)
    if n < 2:
        return np.nan
    statistic = np.abs(deltas.sum(axis=0)).max()
    if n <= 16:
        # Each pattern and its inverse yield the same statistic.
        flips = np.array(list(product([-1, 1], repeat=n - 1)))
        flips = np.column_stack([np.ones(len(flips)), flips])
        simulated = np.abs(flips @ deltas).max(axis=1)
        return np.mean(simulated >= statistic - 1e-12)
    flips = np.random.default_rng(0).choice([-1, 1], size=(9999, n))
    simulated = np.abs(flips @ deltas).max(axis=1)
    return (1 + np.count_nonzero(simulated >= statistic - 1e-12)) / 10000


def compare_modes(rows, field, left, right):
    """Compare canonical sign distributions within matched item and tour."""
    if field not in ("medium", "attribution_method") or left == right:
        raise ValueError("Specify two distinct media or attribution methods")
    x, conflicts = observations(rows)
    if field == "attribution_method":
        meta = rows[["episode_id", field]].drop_duplicates()
        if meta.episode_id.duplicated().any() or meta[field].isna().any():
            raise ValueError("Expected one attribution method per episode")
        x = x.merge(meta, on="episode_id", validate="many_to_one")
    pairs = x[x[field] == left].merge(
        x[x[field] == right], on=["item_id", "tour_id"], suffixes=("_a", "_b")
    )
    days = (pairs.date_a - pairs.date_b).dt.days.abs()
    pairs = pairs.loc[
        days.between(1, 60) & pairs.appearance_id_a.ne(pairs.appearance_id_b)
    ].copy()
    result = {
        "field": field,
        "left": left,
        "right": right,
        "pairs": len(pairs),
        "items": pairs.item_id.nunique(),
        "tours": pairs.tour_id.nunique(),
        "conflicts": conflicts,
    }
    names = ["delta_neg", "delta_zero", "delta_pos"]
    if pairs.empty:
        return {
            **result,
            **dict.fromkeys(names, np.nan),
            "p_value": np.nan,
            "status": "no matched pairs",
        }
    for sign, name in zip([-1, 0, 1], names, strict=True):
        pairs[name] = pairs.sign_a.eq(sign).astype(float) - pairs.sign_b.eq(
            sign
        ).astype(float)
    # Weight items equally within tours and tours equally across the sample.
    items = pairs.groupby(["tour_id", "item_id"])[names].mean()
    tours = items.groupby(level="tour_id").mean()
    p = _tour_test(tours.to_numpy())
    return {
        **result,
        **tours.mean().to_dict(),
        "p_value": p,
        "status": "one tour" if len(tours) == 1 else "diagnostic only",
    }


def measurement_report(rows, forecasts, grades, output, *, contrasts, calls=None):
    """Write post-prediction checks. Never consume grades during prefix fitting."""
    curves = pd.concat(
        [cold_start(rows, forecasts, key=key) for key in ("topic", "item_id")],
        ignore_index=True,
    )
    keys = ["source_id", "episode_id", "item_id", "tour_id"]
    if (
        not grades.grade.isin(["A", "B", "C", "contested"]).all()
        or not grades.source_id.is_unique
    ):
        raise ValueError("Invalid evidence grades")
    scope = rows[keys].merge(
        grades[[*keys, "grade", "canonical_sign"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    if scope.grade.isna().any():
        raise ValueError("Missing or mismatched evidence grades")
    verified = scope.canonical_sign.notna()
    if (scope.grade.isin(["A", "B", "contested"]) & ~verified).any():
        raise ValueError("Unverified evidence cannot support this grade")
    evidence = rows.loc[rows.source_id.isin(scope.loc[verified, "source_id"])].copy()
    aligned = evidence.sign * evidence.polarity
    if not np.array_equal(
        aligned.to_numpy(), scope.loc[verified, "canonical_sign"].to_numpy()
    ):
        raise ValueError("Mismatched canonical signs")
    if not forecasts.pred_sign.isin([-1, 0, 1, 3]).all():
        raise ValueError("Invalid sign call")
    joined = forecasts.merge(
        scope[["source_id", "grade"]], on="source_id", validate="many_to_one"
    )
    headline = joined.loc[joined.grade.isin(["A", "B"])].copy()
    headline["correct"] = headline.sign.eq(headline.pred_sign)
    # Average within question after applying the evidence screen.
    accuracy = (
        headline.groupby(["model", "question_id"])
        .correct.mean()
        .groupby("model")
        .agg(questions="size", accuracy="mean")
        .reindex(forecasts.model.unique())
    )
    accuracy["questions"] = accuracy.questions.fillna(0).astype(int)
    counts = scope.groupby("grade").size().rename("records").reset_index()
    # Keep the original TRAIN frame for scope validation even if nothing was verified.
    audited = rows.assign(
        match_type=rows.match_type.where(
            rows.source_id.isin(evidence.source_id), "UNVERIFIED"
        )
    )
    checks = pd.DataFrame([compare_modes(audited, *c) for c in contrasts])
    if checks.empty:
        raise ValueError("Specify planned medium and attribution contrasts")
    try:
        ceiling = retest(audited, calls)
    except NoRetestPairs:
        ceiling = pd.DataFrame(
            [{"model": "retest", "pairs": 0, "agreement": np.nan, "kappa": np.nan}]
        )
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("cold-start", curves),
        ("grades", counts),
        ("accuracy-ab", accuracy.reset_index()),
        ("mode-contrasts", checks),
        ("retest", ceiling),
    ]:
        table.to_csv(output / f"{name}.csv", index=False)
