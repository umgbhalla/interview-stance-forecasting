"""Per-origin and pooled TRAIN diagnostics. The two terminal origins stay sealed."""

import pandas as pd

from .origins import STARTS, TRAIN_STARTS, windows
from .path_report import ceiling, metrics, synthetic
from .paths import FLOORS, nested


def fixture():
    x = synthetic()
    days = []
    for year, count in [
        (2009, 6),
        (2011, 2),
        (2013, 4),
        (2016, 2),
        (2019, 2),
        (2025, 2),
        (2026, 2),
    ]:
        days.extend(
            pd.date_range(f"{year}-05-01", periods=count, freq="14D").strftime(
                "%Y-%m-%d"
            )
        )
    return x.assign(date=x.date.map(dict(zip(x.date.unique(), days, strict=True))))


def evaluate(rows, specs, plugins, *, simulate=False):
    """One attribution and medium stratum. All paths share the same windows."""
    if simulate:
        if not rows.attribution_method.eq("synthetic").all():
            raise ValueError("Terminal window simulation requires synthetic data")
    elif rows.date.ge(STARTS[len(TRAIN_STARTS)]).any():
        raise ValueError("Terminal windows remain sealed")
    starts = STARTS if simulate else TRAIN_STARTS
    blocks = list(windows(rows, starts))
    if rows.date.nunique() < 8:
        raise ValueError("Insufficient dates for evaluation")
    oof, decisions = nested(rows, specs, plugins, starts=starts)
    records = []
    curves = []
    cold = []
    for i in range(len(starts) + 1):
        if i:
            fit, valid = blocks[i - 1]
            group = oof if oof.empty else oof.loc[oof.fold.eq(i)]
            reason = decisions[i - 1].get("status")
            counts = {"prefix_answers": len(fit), "window_answers": len(valid)}
            if not reason and set(valid.source_id) != set(group.source_id):
                raise ValueError("Incomplete outer predictions")
        else:
            group = oof
            reason = "no eligible windows" if oof.empty else None
            counts = {"window_answers": sum(len(v) for _, v in blocks)}
        fold = str(i) if i else "pooled"
        ratios = ceiling(rows, group) if not group.empty else {}
        for path in [*FLOORS, "P1", "P2", *plugins, "P6", "selected"]:
            key = {"fold": fold, "path": path}
            if reason:
                records.append({**key, **counts, "status": reason})
                continue
            part = group.loc[group.path.eq(path)]
            if (
                part.source_id.duplicated().any()
                or len(part) != group.source_id.nunique()
            ):
                raise ValueError("Every answer must occur exactly once per path")
            scores, risk, by_count = metrics(part)
            records.append(
                {
                    **key,
                    **counts,
                    "status": "scored",
                    "answers": len(part),
                    "questions": part.question_id.nunique(),
                    "episodes": part.episode_id.nunique(),
                    **scores,
                    **ratios.get(path, {}),
                }
            )
            curves.append(risk.assign(**key))
            cold.append(by_count.assign(**key))
        if "P5" not in plugins:
            records.append(
                {
                    "fold": fold,
                    "path": "P5",
                    "status": "insufficient verified shared items",
                }
            )
    return (
        pd.DataFrame(records),
        oof,
        decisions,
        pd.concat(curves) if curves else pd.DataFrame(),
        pd.concat(cold) if cold else pd.DataFrame(),
    )
