"""Selective sign risk and proper scores from outer validation predictions only."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .primary import COVERAGE
from .score import check_candidates, cluster_weights


def _question_losses(rows):
    required = [
        "question_id",
        "episode_id",
        "fold",
        "p_neg",
        "p_zero",
        "p_pos",
        "sign",
        "weight",
        "pred_sign",
        "pred_stance",
    ]
    probs = rows[["p_neg", "p_zero", "p_pos"]]
    groups = rows.groupby("question_id", sort=True)
    if (
        rows.empty
        or rows[required].isna().any().any()
        or not rows.source_id.is_unique
        or not rows.sign.isin([-1, 0, 1]).all()
        or not rows.pred_sign.isin([-1, 0, 1, 3]).all()
        or not rows.pred_stance.isin(range(-2, 3)).all()
        or not np.allclose(rows.weight, 1 / groups.source_id.transform("size"))
        or not probs.ge(0).all().all()
        or not np.allclose(probs.sum(axis=1), 1)
        or rows.groupby("episode_id").fold.nunique().gt(1).any()
        or groups[["episode_id", "fold", *probs.columns, "pred_sign", "pred_stance"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError(
            "expected one outer forecast per question, with intact episodes"
        )
    if "fit_end" in rows and not rows.date.gt(rows.fit_end).all():
        raise ValueError("validation predictions must be strictly out of time")
    # Primary abstentions retain a forced ordinal decision. Other candidates
    # can have different sign and ordinal modes, so preserve their sign calls.
    forced = rows.pred_sign.where(rows.pred_sign.ne(3), np.sign(rows.pred_stance))
    y = rows.sign.lt(0).astype(float)
    truth = np.where(y, rows.p_neg, 1 - rows.p_neg)
    losses = rows.assign(
        confidence=probs.max(axis=1),
        error=forced.ne(rows.sign).astype(float),
        brier=(y - rows.p_neg) ** 2,
        log_loss=-np.log(np.maximum(truth, 1e-15)),
    )
    return losses.groupby("question_id", sort=True).agg(
        episode_id=("episode_id", "first"),
        confidence=("confidence", "first"),
        error=("error", "mean"),
        brier=("brier", "mean"),
        log_loss=("log_loss", "mean"),
    )


def risk_coverage(predictions, *, draws=1000, seed=0):
    """Pool outer forecasts. Reuse identical whole-episode draws for all models."""
    check_candidates(predictions.model.unique())
    curves, summaries = [], []
    ref = predictions.loc[predictions.model == "drift"].sort_values("source_id")
    q0 = _question_losses(ref)
    boot = cluster_weights(q0.episode_id, draws, seed)
    weights = np.vstack([np.ones(len(q0)), boot])
    weights /= weights.sum(axis=1, keepdims=True)
    base = weights @ q0.brier.to_numpy()
    keys = ["source_id", "question_id", "episode_id", "fold", "sign", "weight"]
    for name, rows in predictions.groupby("model"):
        if (
            not rows.sort_values("source_id")[keys]
            .reset_index(drop=True)
            .equals(ref[keys].reset_index(drop=True))
        ):
            raise ValueError("unpaired outer predictions")
        q = _question_losses(rows)
        # Same tie break as coverage_matched: lexicographic question ID.
        order = np.argsort(-q.confidence.to_numpy(), kind="stable")
        errors = q.error.to_numpy()[order]
        ranks = np.arange(1, len(q) + 1)
        risk = errors.cumsum() / ranks
        curves.append(
            pd.DataFrame(
                {
                    "model": name,
                    "accepted": ranks,
                    "coverage": ranks / len(q),
                    "confidence": q.confidence.to_numpy()[order],
                    "risk": risk,
                }
            )
        )
        keep = max(1, round(COVERAGE * len(q)))
        brier = weights @ q.brier.to_numpy()
        summary = {
            "model": name,
            "episodes": q.episode_id.nunique(),
            "questions": len(q),
            "coverage": keep / len(q),
            "risk_at_target": risk[keep - 1],
            "aurc": risk.mean(),
        }
        for metric, values in {
            "log_loss": weights @ q.log_loss.to_numpy(),
            "brier": brier,
            "brier_skill": 1
            - np.divide(brier, base, out=np.full_like(base, np.nan), where=base > 0),
        }.items():
            summary[metric] = values[0]
            valid = values[1:][np.isfinite(values[1:])]
            summary[metric + "_low"], summary[metric + "_high"] = (
                np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            )
        summaries.append(summary)
    return pd.concat(curves, ignore_index=True), pd.DataFrame(summaries)


def write_risk_report(predictions, output):
    """Write a track's outer score intervals and full empirical risk curve."""
    curves, summary = risk_coverage(predictions)
    output.mkdir(parents=True, exist_ok=True)
    curves.to_csv(output / "risk-coverage.csv", index=False)
    summary.to_csv(output / "aurc.csv", index=False)
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.subplots()
    for name, curve in curves.groupby("model"):
        ax.step(
            np.r_[0, curve.coverage],
            np.r_[curve.risk.iloc[0], curve.risk],
            where="pre",
            label=name,
            linestyle="--" if name == "selected" else "-",
        )
    ax.axvline(COVERAGE, color="gray", linestyle=":")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Fraction of questions answered",
        ylabel="Sign error among answers",
    )
    ax.legend()
    fig.savefig(output / "risk-coverage.png", dpi=150)
    lines = [
        "### Outer procedure estimates by episode",
        "",
        "Model | Log loss [95% CI] | Brier [95% CI] | AURC | Coverage | Risk at target",
        "---|---:|---:|---:|---:|---:",
    ]
    for r in summary.itertuples():
        lines.append(
            f"{r.model} | {r.log_loss:.3f} [{r.log_loss_low:.3f}, {r.log_loss_high:.3f}] | "
            f"{r.brier:.3f} [{r.brier_low:.3f}, {r.brier_high:.3f}] | {r.aurc:.3f} | {r.coverage:.1%} | {r.risk_at_target:.3f}"
        )
    lines += [
        "",
        f"![Sign risk by coverage]({output.name}/risk-coverage.png)",
        "",
        f"[Curve]({output.name}/risk-coverage.csv) · [Episode bootstrap intervals]({output.name}/aurc.csv)",
        "",
        "AURC averages sign error among accepted questions over all attainable positive coverage levels. Lower is better. Rank by maximum sign probability with question ID breaking ties. Target 80% of distinct questions, rounded to the nearest question. Proper losses use every question.",
    ]
    return "\n".join(lines)
