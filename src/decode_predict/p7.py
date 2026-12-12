"""P7 TRAIN selection and reproducible numerical state. No terminal input paths."""

import hashlib
import json
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .cv import folds
from .host_eval import sha
from .paths import QUERY, check, loss
from .topic_replay import assign_topics, codes
from .v1_run import load

GRID = Path("configs/paths/p7.json")
CFG = json.loads(GRID.read_text())
SEEDS = CFG["seeds"]
CAT = CFG["categorical"]
NUM = CFG["numeric"]


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def training(scale, folder, topics):
    receipt = Path("reports/prereg/train-fit.json")
    if (
        sha(receipt)
        != "d3fd3ad010d1d5d2590441d477cdc57d9ee696631b1880be68a87497ea0aa626"
    ):
        raise ValueError("Changed registration")
    frozen = json.loads(receipt.read_text())
    bank = Path("research/topic_bank.csv")
    cross = folder / "occasion-v1-episodes.parquet"
    for f in [topics, bank, cross]:
        if sha(f) != frozen["inputs"][f.name]:
            raise ValueError("Changed host inputs")
    rows = load(
        scale,
        folder / "occasion-v1.parquet",
        Path("data/raw/ben-affleck/host_inputs_v3.parquet"),
        Path("data/derived/ben-affleck/audit-eligible-train-host-v1.csv"),
    )
    mapping = {
        r.id: r.parent or r.id
        for r in pd.read_csv(bank, keep_default_na=False).itertuples()
    }
    records = json.loads(topics.read_text())
    rows = assign_topics(
        rows, codes(records, mapping, [r["question_id"] for r in records])
    )
    check(rows)
    if (
        digest(rows.drop(columns="q_embedding").to_dict("records"))
        != frozen["train"]["row_digest"]
        or digest(np.stack(rows.q_embedding).tolist()) != frozen["train"]["embeddings"]
    ):
        raise ValueError("Not the registered b8c9900 full cohort")
    return rows


def history(fit, queries):
    """Date blocks see only earlier fit labels, one vote per distinct question."""
    h = (
        fit[["date", "question_id", "ref_topic_parent", "ref_topic_leaf"]]
        .drop_duplicates("question_id")
        .copy()
    )
    h["neg"] = h.question_id.map(fit.sign.lt(0).groupby(fit.question_id).mean())
    result = pd.DataFrame(index=queries.index, columns=NUM, dtype=float)
    for day, group in queries.groupby("date"):
        prior = h[h.date < day]
        rate = (prior.neg.sum() + 0.5) / (len(prior) + 1.5)
        gap = (
            (pd.Timestamp(day) - pd.Timestamp(prior.date.max())).days
            if len(prior)
            else 0
        )
        result.loc[group.index, ["year", "gap_days", "overall_rate"]] = [
            int(day[:4]),
            gap,
            rate,
        ]
        for level in ["parent", "leaf"]:
            key = "ref_topic_" + level
            counts = (
                prior[prior[key] != "missing"].groupby(key).neg.agg(["sum", "size"])
            )
            rates = (counts["sum"] + 0.5) / (counts["size"] + 1.5)
            result.loc[group.index, level + "_rate"] = (
                group[key].map(rates).fillna(rate)
            )
            if level == "leaf":
                result.loc[group.index, "leaf_count"] = (
                    group[key].map(counts["size"]).fillna(0)
                )
    return result


class Prefix:
    def __init__(self, fit):
        check(fit)
        self.fit = fit.reset_index(drop=True)
        q = self.fit.drop_duplicates("question_id")
        self.pca = PCA(n_components=min(CFG["pca"], len(q) - 1), svd_solver="full").fit(
            np.stack(q.q_embedding)
        )
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            q[CAT]
        )
        self.scale = StandardScaler().fit(self.continuous(q))
        self.x = self.transform(self.fit)
        self.y = self.fit.sign.lt(0).to_numpy(dtype=int)
        self.w = self.fit.weight.to_numpy()
        self.groups = (
            ["embedding"] * 32
            + NUM
            + [k for k, c in zip(CAT, self.encoder.categories_, strict=True) for _ in c]
        )

    def continuous(self, q):
        z = self.pca.transform(np.stack(q.q_embedding))
        return np.column_stack(
            [np.pad(z, ((0, 0), (0, 32 - z.shape[1]))), history(self.fit, q)]
        )

    def transform(self, q):
        return np.column_stack(
            [self.scale.transform(self.continuous(q)), self.encoder.transform(q[CAT])]
        )

    def query(self, q):
        if (
            self.fit.date.max() >= q.date.min()
            or q.episode_id.isin(self.fit.episode_id).any()
            or q.question_id.isin(self.fit.question_id).any()
        ):
            raise ValueError("Require strictly earlier TRAIN prefix")
        return self.transform(q[QUERY].reset_index(drop=True))

    def state(self):
        return {
            "basis": self.pca.components_.tolist(),
            "center": self.pca.mean_.tolist(),
            "mean": self.scale.mean_.tolist(),
            "scale": self.scale.scale_.tolist(),
            "categories": [c.tolist() for c in self.encoder.categories_],
        }


def grid():
    a, b = CFG["P7a"], CFG["P7b"]
    return [
        ("P7a", *t) for t in product(a["depth"], a["learning_rate"], a["trees"])
    ] + [("P7b", *t) for t in product(b["width"], b["alpha"])]


def train(prefix, key, seed, valid=None):
    x, y, w = prefix.x, prefix.y, prefix.w
    if np.unique(y).size == 1:
        return float((w @ y + 0.5) / (w.sum() + 1.5))
    if key[0] == "P7b":
        cfg = CFG["P7b"]
        model = MLPClassifier(
            hidden_layer_sizes=(key[1],),
            alpha=key[2],
            activation=cfg["activation"],
            solver=cfg["solver"],
            max_iter=cfg["max_iter"],
            random_state=seed,
        )
        return model.fit(x, y, sample_weight=w)
    _, depth, lr, n = key
    cfg = CFG["P7a"]
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": lr,
        "max_depth": depth,
        "num_leaves": 2**depth,
        "min_data_in_leaf": cfg["min_data_in_leaf"],
        "feature_fraction": cfg["feature_fraction"],
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 1,
        "verbosity": -1,
    }
    ds = lgb.Dataset(x, label=y, weight=w)
    opts = {}
    if valid is not None:
        z, rows = valid
        opts = {
            "valid_sets": [
                lgb.Dataset(
                    z,
                    label=rows.sign.lt(0).astype(int),
                    weight=rows.weight,
                    reference=ds,
                )
            ],
            "callbacks": [lgb.early_stopping(cfg["patience"], verbose=False)],
        }
    return lgb.train(params, ds, num_boost_round=n, **opts)


def probability(model, x):
    if isinstance(model, float):
        return np.full(len(x), model)
    if isinstance(model, lgb.Booster):
        return model.predict(x, num_threads=1)
    return model.predict_proba(x)[:, 1]


def select(rows):
    """No outer metrics. Return each family's refit specification and winner."""
    check(rows)
    keys = grid()
    totals = dict.fromkeys(keys, 0.0)
    counts = {k: [] for k in keys}
    for fit, valid in folds(rows, rows.date):
        prefix = Prefix(fit)
        z = prefix.query(valid)
        for key in keys:
            prob = []
            for seed in SEEDS:
                model = train(prefix, key, seed, (z, valid))
                if isinstance(model, lgb.Booster):
                    counts[key].append(model.best_iteration)
                prob.append(probability(model, z))
            totals[key] += float(valid.weight @ loss(valid.sign, np.mean(prob, axis=0)))
    chosen = {}
    for family in ("P7a", "P7b"):
        key = min((k for k in keys if k[0] == family), key=totals.get)
        chosen[family] = (
            (*key[:-1], int(np.median(counts[key]))) if counts[key] else key
        )
    return chosen, min(keys, key=totals.get)[0]


def freeze(rows):
    with threadpool_limits(limits=1):
        choices, winner = select(rows)
        p = Prefix(rows)
        models = [train(p, choices[winner], seed) for seed in SEEDS]
        states = []
        for model in models:
            if isinstance(model, lgb.Booster):
                states.append(model.model_to_string())
            else:
                states.append([v.tolist() for v in [*model.coefs_, *model.intercepts_]])
        return {
            "M2": winner,
            "refit": choices,
            "seeds": SEEDS,
            "preprocessing": digest(p.state()),
            "models": [digest(s) for s in states],
            "grid": sha(GRID),
            "code": sha(Path(__file__)),
            "original_fit": sha(Path("reports/prereg/train-fit.json")),
        }
