"""Post-prediction TRAIN diagnostics for reviewed, directed item links."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .retest import BINS, cold_start, retest, variance_components


def _calls(rows, forecasts):
    # Preserve the actual sign decision when sign and ordinal modes differ.
    keys = ["source_id", "episode_id", "question_id"]
    pred = forecasts[[*keys, "model", "pred_sign", "pred_stance"]].merge(
        rows[[*keys, "split", "item_id", "mode", "match_type", "polarity"]],
        on=keys,
        validate="many_to_one",
    )
    if pred.model.eq("retest").any():
        raise ValueError("Reserved model name for the retest reference")
    if not pred.loc[pred.pred_sign.eq(3), "pred_stance"].isin(range(-2, 3)).all():
        raise ValueError("Abstentions need a forced ordinal call")
    if not pred.pred_sign.isin([-1, 0, 1, 3]).all():
        raise ValueError("Invalid sign decision")
    forced = pred.pred_sign.where(pred.pred_sign.ne(3), np.sign(pred.pred_stance))
    own = pred["mode"].eq("own") & pred.match_type.eq("SAME_ITEM")
    calls = pred.assign(forced_sign=forced * pred.polarity).loc[own]
    # A single episode-item vote must not be chosen in response to the answer.
    # Retain only cells with a consistent decision for every paired model.
    counts = calls.groupby(["episode_id", "item_id", "model"]).forced_sign.nunique()
    conflicts = counts[counts > 1].index.droplevel("model").unique()
    cells = ["episode_id", "item_id"]
    keep = ~pd.MultiIndex.from_frame(calls[cells]).isin(conflicts)
    return calls[keep].drop_duplicates(["model", *cells]), len(conflicts)


def _plot(curves, path):
    models = sorted(curves.model.unique())
    fig = Figure(figsize=(9, 2.2 * len(models) + 0.8), layout="constrained")
    axes = fig.subplots(len(models), 2, sharex=True, sharey=True, squeeze=False)
    x = np.arange(len(BINS))
    for i, name in enumerate(models):
        for col, key in enumerate(["item_id", "topic"]):
            ax = axes[i, col]
            g = (
                curves[(curves.model == name) & (curves.key == key)]
                .set_index("prior")
                .loc[BINS]
            )
            ax.plot(x, g.log_loss, "o-", color="#136e75")
            ax.vlines(x, g.low, g.high, color="#136e75", lw=2)
            ax.set_xticks(x, BINS)
            ax.set_xlim(-0.25, len(BINS) - 0.75)
            if g.log_loss.isna().all():
                ax.text(
                    0.5, 0.5, "No observations", transform=ax.transAxes, ha="center"
                )
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.2)
            if i == 0:
                ax.set_title(["Same canonical item", "Same host topic"][col])
            if col == 0:
                ax.set_ylabel(name + "\nLog loss")
            if i == len(models) - 1:
                ax.set_xlabel("Earlier fit questions")
    fig.suptitle("TRAIN · P(negative) log loss and 95% tour intervals")
    fig.savefig(path, dpi=125)


def write_ceiling_report(rows, forecasts, output):
    """Supply verified TRAIN rows and all paired outer forecasts for one track."""
    curves = pd.concat(
        [cold_start(rows, forecasts, key=key) for key in ("item_id", "topic")],
        ignore_index=True,
    )
    calls, excluded = _calls(rows, forecasts)
    try:
        result = retest(rows, None if calls.empty else calls)
    except ValueError as exc:
        if str(exc) != "No independent retest pairs within 60 days":
            raise
        result = pd.DataFrame([{"model": "retest", "pairs": 0, "tours": 0}])
    names = ["retest", *sorted(forecasts.model.unique())]
    summary = result.set_index("model").reindex(names)
    for field in [
        "accuracy",
        "agreement",
        "kappa",
        "ceiling_share",
        "ceiling_share_low",
        "ceiling_share_high",
    ]:
        if field not in summary:
            summary[field] = np.nan
    for field in ["pairs", "tours"]:
        summary[field] = summary[field].fillna(0).astype(int)
    summary["status"] = np.select(
        [summary.pairs.eq(0), summary.agreement.eq(0), summary.tours.lt(2)],
        ["no matched pairs", "zero retest agreement", "one tour, no interval"],
        default="estimated",
    )
    summary["excluded_prediction_conflicts"] = excluded
    try:
        variance = variance_components(rows).assign(status="estimated")
        variance.loc[variance.share.isna(), "status"] = "constant signs"
    except ValueError as exc:
        if not str(exc).startswith("Unidentifiable"):
            raise
        variance = pd.DataFrame(
            {
                "component": ["item_id", "episode_id", "medium", "residual"],
                "variance": np.nan,
                "share": np.nan,
                "status": "insufficient crossing",
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "ceiling-shares.csv")
    variance.to_csv(output / "variance-components.csv", index=False)
    curves.to_csv(output / "cold-start.csv", index=False)
    _plot(curves, output / "cold-start.png")
