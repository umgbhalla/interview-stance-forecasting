"""Four frozen TRAIN origins. No terminal evaluator."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from decode_predict.dynamic_paths import p3
from decode_predict.host_eval import sha
from decode_predict.origins import TRAIN_STARTS, windows
from decode_predict.p7 import SEEDS, Prefix, probability, select, train, training
from decode_predict.path_report import metrics
from decode_predict.paths import QUERY, loss
from decode_predict.score import cluster_weights


def summarize(g):
    result = {}
    for name in ["P0.uniform", "P3", "P7a", "P7b"]:
        stat, _, _ = metrics(g.assign(p_neg=g[name]))
        result[name] = stat
        for baseline in ["P0.uniform", "P3"]:
            delta = loss(g.sign, g[name]) - loss(g.sign, g[baseline])
            w = cluster_weights(g.episode_id) * g.weight.to_numpy()
            stat[baseline + "_delta"] = np.average(delta, weights=g.weight)
            stat[baseline + "_lo"], stat[baseline + "_hi"] = np.quantile(
                (w @ delta) / w.sum(axis=1), [0.025, 0.975]
            )
    return result


def run(rows, out):
    blocks = []
    changes = []
    choices = []
    for fold, (fit, g) in enumerate(windows(rows, TRAIN_STARTS), 1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            settings, winner = select(fit)
            prefix = Prefix(fit)
            q = g[QUERY].drop_duplicates("question_id").reset_index(drop=True)
            idx = pd.Index(q.question_id).get_indexer(g.question_id)
            z = prefix.query(q)
            b = g[
                ["source_id", "episode_id", "tour_id", "question_id", "sign", "weight"]
            ].copy()
            b["fold"] = fold
            b["prior_answers"] = (
                g.topic.map(fit.groupby("topic").question_id.nunique())
                .fillna(0)
                .where(g.topic.ne("missing"), -1)
            )
            b["P0.uniform"] = 1 / 3
            b["P3"] = p3(fit, q)[idx]
            for name, key in settings.items():
                models = [train(prefix, key, seed) for seed in SEEDS]

                def mean_prediction(x, models=models, idx=idx):
                    return np.mean([probability(m, x) for m in models], axis=0)[idx]

                b[name] = mean_prediction(z)
                base = loss(g.sign, b[name])
                for group in sorted(set(prefix.groups)):
                    mask = np.array(prefix.groups) == group
                    for seed in SEEDS:
                        perm = z.copy()
                        perm[:, mask] = z[
                            np.random.default_rng(seed).permutation(len(z))
                        ][:, mask]
                        diff = loss(g.sign, mean_prediction(perm)) - base
                        changes.append(
                            {
                                "fold": fold,
                                "path": name,
                                "feature": group,
                                "seed": seed,
                                "questions": len(q),
                                "change": np.average(diff, weights=g.weight),
                            }
                        )
            blocks.append(b)
        other = [w for w in caught if w.category != ConvergenceWarning]
        if other:
            raise RuntimeError(str(other[0].message))
        choices.append(
            {
                "fold": fold,
                "refits": settings,
                "winner": winner,
                "mlp_iteration_limits": len(caught),
            }
        )
    data = pd.concat(blocks, ignore_index=True)
    if (
        len(data) != 327
        or data.question_id.nunique() != 149
        or not data.source_id.is_unique
        or not np.allclose(data.groupby("question_id").weight.sum(), 1)
    ):
        raise ValueError("Changed validation support")
    if not np.isfinite(data[["P7a", "P7b"]]).all().all():
        raise ValueError("Invalid predictions")
    results = []
    for window, part in [("pooled", data), *data.groupby("fold")]:
        for name, stat in summarize(part).items():
            results.append(
                {
                    "fold": str(window),
                    "path": name,
                    "questions": part.question_id.nunique(),
                    "answers": len(part),
                    "appearances": part.episode_id.nunique(),
                    **stat,
                }
            )
    scores = pd.DataFrame(results)
    ref = pd.read_csv("reports/paths/host-topics/updated-scores.csv").query(
        "scope=='full' and cohort=='strong+weak' and path in ['P0.uniform','P3']"
    )
    pairs = scores.merge(ref, on=["fold", "path"], validate="one_to_one")
    if len(pairs) != 10 or not np.allclose(
        pairs.log_loss_x, pairs.log_loss_y, atol=1e-12, rtol=0
    ):
        raise ValueError("Reference forecast mismatch")
    change = pd.DataFrame(changes)
    grouped = change.groupby(["path", "feature"])
    importance = (
        (
            change.change.mul(change.questions)
            .groupby([change.path, change.feature])
            .sum()
            / grouped.questions.sum()
        )
        .rename("mean_loss_increase")
        .reset_index()
    )
    out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(out / "scores.csv", index=False)
    data.to_csv(out / "forecasts.csv", index=False)
    importance.to_csv(out / "importance.csv", index=False)
    change.to_csv(out / "permutations.csv", index=False)
    (out / "choices.json").write_text(
        json.dumps(choices, sort_keys=True, indent=2) + "\n"
    )
    receipt = {
        "script": sha(Path(__file__)),
        "M2": sha(Path("reports/prereg/m2-fit.json")),
        "outputs": {p.name: sha(p) for p in out.iterdir()},
    }
    (out / "manifest.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["scale", "folder", "topics", "out"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    with threadpool_limits(limits=1):
        run(training(**args), out)
