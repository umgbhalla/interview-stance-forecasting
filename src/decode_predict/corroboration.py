"""TRAIN-only evidence grades, never predictors. Pairing spec §4.2."""

import pandas as pd
from scipy.stats import binomtest


def agreement_interval(agreements, pairs):
    """Descriptive Wilson interval only. Requires independent pairs."""
    return tuple(
        map(float, binomtest(agreements, pairs).proportion_ci(method="wilson"))
    )


def grade_evidence(records):
    """Grade each item as of the response date using (date - 12 months, date]."""
    x = records.copy().reset_index(drop=True)
    meta = [
        "appearance_id",
        "episode_id",
        "tour_id",
        "date",
        "medium",
        "tsp",
        "duration_seconds",
    ]
    required = [
        *meta,
        "item_id",
        "source_id",
        "match_type",
        "mode",
        "explicit_or_inferred",
        "split",
    ]
    if (
        x.empty
        or x[required].isna().any().any()
        or not x.split.eq("train").all()
        or not x.source_id.is_unique
        or not x.tsp.isin([2, 3, 4]).all()
        or not x.duration_seconds.ge(0).all()
    ):
        raise ValueError("Expected uniquely identified TRAIN evidence")
    x["date"] = pd.to_datetime(x.date, utc=True, errors="raise").dt.normalize()
    if (
        x.groupby("episode_id")[meta].nunique().gt(1).any().any()
        or x.groupby("appearance_id")[["tour_id", "date", "medium"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Inconsistent appearance metadata")
    for field in ["attribution_verified", "quote_verified", "self_authored"]:
        if not pd.api.types.is_bool_dtype(x[field]):
            raise ValueError("Expected boolean evidence flags")
    direct = (
        x["mode"].eq("own")
        & x.match_type.eq("SAME_ITEM")
        & x.explicit_or_inferred.eq("explicit")
        & x.attribution_verified.fillna(False)
        & x.quote_verified.fillna(False)
        & x.sign.isin([-1, 0, 1])
        & x.polarity.isin([-1, 1])
    )
    x["canonical_sign"] = (x.sign.where(direct) * x.polarity.where(direct)).astype(
        "Int64"
    )
    x["strong"] = (
        x.self_authored.fillna(False)
        | (x.tsp.eq(3) & x.duration_seconds.ge(1200))
        | (x.tsp.eq(4) & x.medium.eq("testimony"))
    )
    # A re-upload and the original share one appearance. Short junket
    # interviews on the same press day also count as a single source.
    x["unit"] = [
        ("day", r.tour_id, r.date)
        if r.medium == "junket"
        else ("appearance", r.appearance_id)
        for r in x.itertuples()
    ]
    x["grade"] = "C"
    x["independent_sources"] = 0
    for _, group in x.loc[direct].groupby("item_id"):
        for date, current in group.groupby("date"):
            window = group[
                (group.date > date - pd.DateOffset(months=12)) & (group.date <= date)
            ]
            by = window.groupby("unit", sort=False).canonical_sign
            # Conflicting reports from one source cannot corroborate either sign.
            usable = window[by.transform("nunique") == 1]
            n = usable.unit.nunique()
            x.loc[current.index, "independent_sources"] = n
            if usable.canonical_sign.nunique() > 1:
                x.loc[current.index, "grade"] = "contested"
                continue
            if n == 0:
                continue
            strong = usable.strong.any()
            grade = (
                "A"
                if n >= 2 and strong
                else "B"
                if strong or usable.date.nunique() >= 2
                else "C"
            )
            x.loc[current.index.intersection(usable.index), "grade"] = grade
    x["headline_eligible"] = x.grade.isin(["A", "B"])
    return x[
        [
            "source_id",
            "item_id",
            "episode_id",
            "tour_id",
            "date",
            "canonical_sign",
            "independent_sources",
            "grade",
            "headline_eligible",
        ]
    ]
