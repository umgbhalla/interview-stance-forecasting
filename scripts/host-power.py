"""Supplement registration #4756 using only its frozen TRAIN outer forecasts."""

import argparse
import json
from pathlib import Path

import pandas as pd

from decode_predict import power, risk
from decode_predict.host_eval import sha

ANCHOR = "feb6d83493b5148e69dcf81fd347033e7f77b11ef842b9992c64b96b146494e3"
EFFECT = 0.05


def crossing(grid, target, column="power"):
    hits = grid.loc[grid[column] >= target, "skill"]
    return "unreached" if hits.empty else f"{hits.min():.0%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("runs/host-primary"))
    parser.add_argument("--out", type=Path, default=Path("runs/host-power"))
    args = parser.parse_args()
    out = args.out
    source = args.frozen / "registration.json"
    if sha(source) != ANCHOR or out.resolve().is_relative_to(args.frozen.resolve()):
        raise ValueError("require unchanged #4756 and separate output")
    anchor = json.loads(source.read_text())
    tables, inputs = [], {}
    for track in ("publisher", "inclusive"):
        path = args.frozen / track / "predictions.csv"
        inputs[track] = sha(path)
        if inputs[track] != anchor[track]["prediction_sha256"]:
            raise ValueError("outer forecasts changed")
        tables.append(
            f"## {track}\n\n" + risk.write_risk_report(pd.read_csv(path), out / track)
        )

    scores = pd.read_csv(out / "publisher/aurc.csv").set_index("model")
    selected = scores.loc["selected"]
    reference = scores.loc["logistic", "brier_skill"]
    grid = power.power_grid(reference)
    grid.to_csv(out / "power.csv", index=False)
    rows = []
    for name, curve in grid.groupby("scenario", sort=False):
        point = curve.loc[curve.skill == EFFECT].iloc[0]
        rows.append(
            f"{name} | {point.questions} | {point.no_negatives:.2%} | {point.power:.2%} | {point.mc_se:.2%} | {crossing(curve, 0.5)} | {crossing(curve, 0.8)} | {crossing(curve, 0.8, 'unrestricted_power')}"
        )
    plan = grid.loc[grid.scenario == "caption-heavy"].set_index("skill")
    descriptive = bool(plan.loc[EFFECT, "power"] < 0.5)
    decision = "descriptive only" if descriptive else "eligible after audit"
    lines = [
        f"""# C7 and C11 supplement to #4756

**Headline** TRAIN publisher outer CV, selected procedure (B1 drift in every fold).
P(negative) log loss {selected.log_loss:.4f} [{selected.log_loss_low:.4f}, {selected.log_loss_high:.4f}],
Brier {selected.brier:.4f} [{selected.brier_low:.4f}, {selected.brier_high:.4f}].
These are provisional labels and only {selected.episodes:.0f} episodes. The overlapping fit windows and few clusters limit precision.
The intervals resample validation episodes 1,000 times with seed 0, holding forecasts fixed.
Each question has equal mass divided among its labels. Inclusive is a sensitivity analysis.
Logistic is a challenger. Its outer skill of {reference:.4%} motivates the rounded five-point planning effect.
No held-out data entered this analysis.

## Power decision

Held-out is **{decision}**. Below 50% power at five points in the 24-question scenario,
the headline stays with outer episode CV. Power at the unrounded challenger effect is {plan.loc[reference, "power"]:.2%}.

Scenario | Questions | No negatives | Power at +5 points | MC SE | 50% MDE | 80% MDE | 80% MDE allowing one class
---|---:|---:|---:|---:|---:|---:|---:
""".rstrip(),
        *rows,
        """
MDE is the first simulated relative Brier reduction reaching the target on a five-point grid refined to one point at crossings.
Unreached includes testing a perfect forecast. The last column removes the requirement for both outcomes.
The three assumed allocations over ten episodes are eight singles plus two eights, ten singles and ten eights.
Episode rates follow independent beta distributions with mean 5% and intraclass correlation 0.10.
Each question has a Bernoulli outcome and two Gaussian signals with unit residual variance and correlation 0.5.
Signal means are zero for nonnegatives and d for negatives. Use Bayes probabilities for the marginal prevalence.
Reference d is 0.5. Solve challenger d for the desired population skill against this synthetic reference.
For each of 10,000 trials (seed 20261212), swap paired losses within whole episodes.
Require a positive sum of reference minus challenger losses, both outcomes and a two-sided exact swap p ≤ 0.05.
The test assumes exchangeability under the null. Power depends on the assumed forecast pair and episode mix.
[Simulation grid](power.csv)

Target 80% coverage by batch for selective reporting. The original fitted abstention threshold stays frozen.
The curve uses forced sign decisions before abstention. It does not tune thresholds on labels.
""",
        *tables,
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    manifest = {
        "anchor": ANCHOR,
        "predictions": inputs,
        "coverage": risk.COVERAGE,
        "effect": EFFECT,
        "gate": 0.5,
        "descriptive_only": descriptive,
        "seed": power.SEED,
        "trials": power.TRIALS,
        "scenarios": power.SCENARIOS,
        "code": {
            p.name: sha(p) for p in map(Path, [__file__, power.__file__, risk.__file__])
        },
        "outputs": {
            f: sha(out / f)
            for f in ["README.md", "power.csv"]
            + [
                f"{track}/{file}"
                for track in inputs
                for file in ("aurc.csv", "risk-coverage.csv", "risk-coverage.png")
            ]
        },
    }
    (out / "registration.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
