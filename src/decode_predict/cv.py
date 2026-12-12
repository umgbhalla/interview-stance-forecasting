"""Expanding windows over frozen train dates. Never split an episode or date."""

import numpy as np


def folds(t1, dates):
    days = sorted(set(dates))
    if (
        len(days) < 4
        or not t1.date.isin(days).all()
        or not t1.date.is_monotonic_increasing
    ):
        raise ValueError("Need chronological records on at least four train dates")
    for block in np.array_split(days, 4)[1:]:
        fit = t1.loc[t1.date < block[0]]
        valid = t1.loc[t1.date.isin(block)]
        if valid.empty:
            continue
        if fit.date.nunique() < 2:
            raise ValueError("Content tuning needs two prior dates")
        yield fit.reset_index(drop=True), valid.reset_index(drop=True)
