"""P9/P10 on the digest-locked full TRAIN cohort only."""

import argparse
import json
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from decode_predict import court_trees as trees
from decode_predict import p7, paths
from decode_predict.cv import folds
from decode_predict.dynamic_paths import p3, p4
from decode_predict.host_eval import sha
from decode_predict.origins import TRAIN_STARTS, windows
from decode_predict.path_report import configs, metrics


def base(fit, valid, cfg):
    return paths._forecast(fit, valid, cfg, {"P3": p3, "P4": p4})


def select(rows, cfg, pool):
    groups = {
        "P1": [f"P1.{k}" for k in cfg["P1"]["k"]],
        "P2": [f"P2.{c}" for c in cfg["P2"]["C"]],
        "P3": ["P3"],
        "P4": ["P4"],
    }
    blocks = []
    for fit, valid in folds(rows, rows.date):
        block = base(fit, valid, cfg)
        blend = {"P0.prior": 1.0}
        if blocks:
            past = pd.concat(blocks, ignore_index=True)
            blend = paths._blend(past, paths._choices(past, groups))
        block["P6"] = paths._apply(block, blend)
        batch = trees.inputs(fit, valid)
        block["P9"] = trees.cart(batch)[0]
        for key, (p, _) in zip(
            trees.GRID,
            pool(delayed(trees.forest)(batch, k) for k in trees.GRID),
            strict=True,
        ):
            block[key] = p
        blocks.append(block)
    data = pd.concat(blocks, ignore_index=True)
    choices = paths._choices(data, groups)
    key = paths._pick(data, list(trees.GRID))
    winner = paths._pick(data, [*paths.FLOORS, *choices.values(), "P9", key, "P6"])
    return key, winner, paths._blend(data, choices)


def run(rows, out):
    cfg = configs(Path("runs/paths"))
    decisions = []
    blocks = []
    rules = []
    rankings = []
    with Parallel(n_jobs=4) as pool:
        for i, (fit, valid) in enumerate(
            [*windows(rows, TRAIN_STARTS), (rows, rows.iloc[:0])], 1
        ):
            name = str(i) if len(valid) else "full"
            key, winner, weights = select(fit, cfg, pool)
            batch = trees.inputs(fit, valid)
            p9, rule = trees.cart(batch)
            p10, imp = trees.forest(batch, key)
            decisions.append(
                {
                    "fold": name,
                    "questions": fit.question_id.nunique(),
                    "end": fit.date.max(),
                    "forest": key,
                    "selected": winner,
                }
            )
            print(decisions[-1], flush=True)
            rules.append(f"## {name}\n\n```text\n{rule}\n```\n")
            rankings.extend(
                {"fold": name, "feature": k, "importance": v} for k, v in imp.items()
            )
            if len(valid):
                b = base(fit, valid, cfg)
                b["P6"] = paths._apply(b, weights)
                b["P9"] = p9
                b["P10"] = p10
                b["policy"] = b["P10" if winner == key else winner]
                blocks.append(b.assign(fold=name))
    data = pd.concat(blocks, ignore_index=True)
    assert (
        len(data) == 327
        and data.source_id.is_unique
        and data.question_id.nunique() == 149
        and data.episode_id.nunique() == 26
    )
    old = pd.read_csv("reports/exploratory/p8/scores.csv", dtype={"fold": str})
    extra = []
    for name, b in [("pooled", data), *data.groupby("fold")]:
        for model in ("P3", "P9", "P10", "policy"):
            stat = metrics(b.assign(p_neg=b[model]))[0]
            if model == "P3":
                assert (
                    abs(
                        stat["log_loss"]
                        - old.loc[
                            (old.fold == name) & (old.path == "P3"), "log_loss"
                        ].item()
                    )
                    < 1e-12
                )
            else:
                extra.append(
                    {
                        "fold": name,
                        "path": "1-SE with P9/P10" if model == "policy" else model,
                        **stat,
                    }
                )
    out.mkdir(parents=True, exist_ok=False)
    (out / "trees.md").write_text(
        "# P9 CART rules\n\nOne-hot indicators are 0 or 1. Leaves give P(negative).\n\n"
        + "\n".join(rules)
    )
    pd.DataFrame(rankings).to_csv(out / "importance.csv", index=False)
    pd.concat([old, pd.DataFrame(extra)])[old.columns].to_csv(
        out / "scores.csv", index=False
    )
    pins = {
        p.name: sha(p)
        for p in [
            Path(__file__),
            Path(trees.__file__),
            Path("reports/prereg/train-fit.json"),
            Path("reports/exploratory/p8/scores.csv"),
        ]
    }
    (out / "receipt.json").write_text(
        json.dumps({"folds": decisions, "pins": pins}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["scale", "folder", "topics", "out"]:
        parser.add_argument("--" + k, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    with threadpool_limits(1), parallel_config(backend="loky", inner_max_num_threads=1):
        run(p7.training(**args), out)
