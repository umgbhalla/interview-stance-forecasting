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


def evaluate(rows, specs, plugins, *, simulate=False, pooled=False):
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
    oof, decisions = nested(rows, specs, plugins, starts=starts, pooled=pooled)
    board, risk, cold = _summarize(rows, blocks, oof, decisions, plugins)
    return board, oof, decisions, risk, cold


def _summarize(rows, blocks, oof, decisions, plugins):
    records = []
    curves = []
    cold = []
    for i in range(len(blocks) + 1):
        if i:
            fit, valid = blocks[i - 1]
            group = oof if oof.empty else oof.loc[oof.fold.eq(i)]
            reason = decisions[i - 1].get("status")
            counts = {"prefix_answers": len(fit), "window_answers": len(valid)}
            if not reason and valid.empty:
                reason = "no eligible labels"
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
        pd.concat(curves) if curves else pd.DataFrame(),
        pd.concat(cold) if cold else pd.DataFrame(),
    )


def evaluate_v1(
    rows, specs, plugins, *, sign_agreement=None, simulate=False, pooled=False
):
    """Accepted on-target labels only. Confidence is a post-fit diagnostic."""
    if sign_agreement is not None and not 0.90 <= sign_agreement <= 1:
        raise ValueError("Fresh sign agreement must be at least 0.90")
    if not rows.confidence.isin(["strong", "weak"]).all():
        raise ValueError("Expected accepted strong or weak labels only")
    if "off_target" in rows and not rows.off_target.eq(False).fillna(False).all():
        raise ValueError("Expected on-target labels only")
    board, oof, decisions, risk, cold = evaluate(
        rows, specs, plugins, simulate=simulate, pooled=pooled
    )
    weak = rows.loc[rows.confidence.eq("weak")]
    subset = (
        oof.copy() if oof.empty else oof.loc[oof.source_id.isin(weak.source_id)].copy()
    )
    if not subset.empty:
        subset["weight"] = 1 / subset.groupby(
            ["path", "question_id"]
        ).source_id.transform("size")
    # Condition the retest comparison on the same late weak outcomes. Keep the
    # earlier observation as evidence even when it had unanimous support.
    blocks = [
        (fit, valid.loc[valid.confidence.eq("weak")])
        for fit, valid in windows(rows, STARTS if simulate else TRAIN_STARTS)
    ]
    weak_board, weak_risk, weak_cold = _summarize(
        rows, blocks, subset, decisions, plugins
    )

    def combine(all_rows, weak_rows):
        return pd.concat(
            [all_rows.assign(cohort="strong+weak"), weak_rows.assign(cohort="weak")],
            ignore_index=True,
        )

    scores = combine(board, weak_board)
    scores["fresh_sign_agreement"] = sign_agreement
    scores["validation"] = "pending" if sign_agreement is None else "passed"
    return scores, oof, decisions, combine(risk, weak_risk), combine(cold, weak_cold)
