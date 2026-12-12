"""TRAIN-only P8. No held-out data or score-based feature changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from decode_predict import p7, p8
from decode_predict.dynamic_paths import p3, p4
from decode_predict.host_eval import sha
from decode_predict.origins import TRAIN_STARTS, windows
from decode_predict.path_report import configs, metrics
from decode_predict.paths import _apply, _forecast
from decode_predict.secondary import summarize


def state(model):
    return p7.digest(
        [
            a.tolist()
            for a in (
                model.alpha,
                model.system,
                model.pca.components_,
                model.pca.mean_,
                model.scaler.mean_,
                model.scaler.scale_,
            )
        ]
    )


def run(rows, out):
    cfg = configs(Path("runs/paths"))
    full_sd, full_policy = p8.select(rows, cfg)
    full = p8.IdealPoint(rows, full_sd)
    receipt = {
        "train": sha(Path("reports/prereg/train-fit.json")),
        "code": sha(Path(p8.__file__)),
        "text_sd": full_sd,
        "innovation_variance": full.innovation_variance,
        "state": state(full),
        "policy": full_policy,
    }
    blocks = []
    events = []
    for i, (fit, valid) in enumerate(windows(rows, TRAIN_STARTS), 1):
        sd, selected = p8.select(fit, cfg)
        model = p8.IdealPoint(fit, sd)
        g = _forecast(fit, valid, cfg, {"P3": p3, "P4": p4})
        g = g.assign(
            fold=str(i),
            appearance_id=g.episode_id,
            secondary=model.predict(valid),
            M0=g["P0.uniform"],
            M1=g.P3,
        )
        events.append(
            {
                "fold": i,
                "selected": selected,
                "text_sd": sd,
                "innovation_variance": model.innovation_variance,
                "fit_end": fit.date.max(),
                "fit_questions": len(model.q),
            }
        )
        blocks.append(g)
    data = pd.concat(blocks, ignore_index=True)
    assert (
        data.source_id.is_unique
        and len(data) == 327
        and data.question_id.nunique() == 149
    )
    base = (
        pd.read_csv("reports/paths/host-topics/updated-scores.csv")
        .query("scope=='full' and cohort=='strong+weak'")
        .copy()
    )
    seven = pd.read_csv("reports/secondary/p7/train/scores.csv").query(
        "path in ['P7a','P7b']"
    )
    scores = []
    deltas = {}
    for name, g in [("pooled", data), *data.groupby("fold")]:
        for model in ["P0.uniform", "P3", "P8"]:
            stat, _, _ = metrics(
                g.assign(p_neg=g.secondary if model == "P8" else g[model])
            )
            if model == "P8":
                scores.append({"fold": name, "path": "P8", **stat})
            else:
                saved = base[(base.fold == name) & (base.path == model)].log_loss.item()
                assert abs(stat["log_loss"] - saved) < 1e-12
        deltas[name] = summarize(g)
    all_scores = pd.concat([base, seven, pd.DataFrame(scores)], ignore_index=True)
    policy = []
    for event, g in zip(events, blocks, strict=True):
        chosen = event["selected"]
        if chosen == "P8":
            policy.append(g.assign(p_neg=g.secondary))
        else:
            old = json.loads(
                Path("reports/paths/host-topics/updated-decisions.json").read_text()
            )
            decision = next(
                e for e in old if e["scope"] == "full" and e["fold"] == event["fold"]
            )
            p = (
                _apply(g, decision["weights"])
                if chosen == "P6"
                else g[decision["choices"].get(chosen, chosen)]
            )
            policy.append(g.assign(p_neg=p))
    policy = pd.concat(policy, ignore_index=True)
    extra = [
        {"path": "1-SE with P8", "fold": name, **metrics(g)[0]}
        for name, g in [("pooled", policy), *policy.groupby("fold")]
    ]
    all_scores = pd.concat([all_scores, pd.DataFrame(extra)], ignore_index=True)
    assert np.isfinite(data.secondary).all()
    out.mkdir(parents=True, exist_ok=False)
    for filename, obj in [("fit", receipt), ("folds", events), ("comparisons", deltas)]:
        (out / f"{filename}.json").write_text(
            json.dumps(obj, sort_keys=True, indent=2) + "\n"
        )
    cols = [
        "fold",
        "path",
        "log_loss",
        "log_loss_episode_id_low",
        "log_loss_episode_id_high",
        "brier",
        "ece",
    ]
    all_scores[cols].to_csv(out / "scores.csv", index=False)
    data[["source_id", "fold", "secondary"]].to_csv(
        out / "predictions.csv", index=False
    )
    print(receipt, events, metrics(policy)[0]["log_loss"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["scale", "folder", "topics", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    with threadpool_limits(limits=1):
        run(p7.training(**args), out)
