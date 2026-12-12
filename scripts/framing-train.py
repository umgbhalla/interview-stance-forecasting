"""TRAIN only. Select any W_C secondary without accessing future questions."""

import argparse
import json
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from decode_predict import court_trees as trees
from decode_predict import framing, p7, paths
from decode_predict.cv import folds
from decode_predict.dynamic_paths import p3
from decode_predict.host_eval import sha
from decode_predict.origins import TRAIN_STARTS, windows
from decode_predict.path_report import metrics


def grid(fit, pool):
    blocks = []
    for train, hold in folds(fit, fit.date):
        batch = framing.forest_inputs(train, hold)
        b = hold[["episode_id", "weight", "sign"]].copy()
        for k, (pred, _) in zip(
            trees.GRID,
            pool(delayed(trees.forest)(batch, k) for k in trees.GRID),
            strict=True,
        ):
            b[k] = pred
        blocks.append(b)
    return paths._pick(pd.concat(blocks, ignore_index=True), list(trees.GRID))


def run(rows, out):
    old = pd.read_csv("reports/train/court/scores.csv", dtype={"fold": str})
    blocks = []
    settings = {}
    with Parallel(n_jobs=4) as pool:
        for i, (fit, valid) in enumerate(windows(rows, TRAIN_STARTS), 1):
            key = grid(fit, pool)
            settings[str(i)] = key
            forest, _ = trees.forest(framing.forest_inputs(fit, valid), key)
            counts = fit.groupby("topic").question_id.nunique()
            b = valid.assign(
                prior_answers=valid.topic.map(counts)
                .fillna(0)
                .mask(valid.topic.eq("missing"), -1)
                .astype(int),
                fold=str(i),
                P3=p3(fit, valid),
                P11=framing.FramedP3(fit).predict(valid),
                P12=forest,
            )
            blocks.append(b)
            print(i, key, flush=True)
        data = pd.concat(blocks, ignore_index=True)
        assert (len(data), data.question_id.nunique(), data.episode_id.nunique()) == (
            327,
            149,
            26,
        )
        winner = paths._pick(data, ["P3", "P11", "P12"])
        print("selection", winner, flush=True)
        state = None
        if winner == "P11":
            m = framing.FramedP3(rows)
            state = {
                "keys": m.cells[framing.KEYS].to_dict("records"),
                "alpha": m.alpha.tolist(),
                "system": m.system.tolist(),
            }
        if winner == "P12":
            key = grid(rows, pool)
            settings["full"] = key
            state = {
                "key": key,
                "seeds": list(range(5)),
                "train": p7.digest(rows.drop(columns="q_embedding").to_dict("records")),
                "forest_code": sha(Path(trees.__file__)),
            }
    names = ["P3", "P11", "P12"]
    scores = []
    for name, g in [("pooled", data), *data.groupby("fold")]:
        for k in names:
            stat = metrics(g.assign(p_neg=g[k]))[0]
            if k == "P3":
                assert (
                    abs(
                        stat["log_loss"]
                        - old.loc[
                            (old.fold == name) & (old.path == k), "log_loss"
                        ].item()
                    )
                    < 1e-12
                )
            else:
                scores.append({"fold": name, "path": k, **stat})
    losses = paths._scores(data, names)
    best = min(names, key=losses.get)
    w = paths.cluster_weights(data.episode_id) * data.weight.to_numpy()
    se = float(((w @ paths.loss(data.sign, data[best])) / w.sum(axis=1)).std(ddof=1))
    effects = framing.bootstrap(rows)
    out.mkdir(parents=True, exist_ok=False)
    if state is not None:
        (out / "secondary.json").write_text(
            json.dumps(state, sort_keys=True, allow_nan=False) + "\n"
        )
    pins = {
        f.name: sha(f)
        for f in [
            Path(__file__),
            Path(framing.__file__),
            Path(trees.__file__),
            Path("reports/prereg/W_C.md"),
            Path("reports/prereg/train-fit.json"),
            Path("reports/train/court/scores.csv"),
        ]
    }
    receipt = {
        "pins": pins,
        "framing": framing.PIN,
        "settings": settings,
        "loss": losses,
        "best_se": se,
        "secondary": None if winner == "P3" else winner,
        "state_sha": sha(out / "secondary.json") if state is not None else None,
        "negative_vs": effects,
    }
    (out / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    pd.concat([old, pd.DataFrame(scores)])[old.columns].to_csv(
        out / "scores.csv", index=False
    )
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["scale", "folder", "topics", "framing", "out"]:
        parser.add_argument("--" + k, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    folder = args.pop("framing")
    with threadpool_limits(1), parallel_config(backend="loky", inner_max_num_threads=1):
        run(framing.attach(p7.training(**args), folder, args["topics"]), out)
