"""C8 logistic year walk with centered medium effects and tour dependence."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, ndtr, roots_hermitenorm, softmax

from .negativity import HierarchicalNegativity

META = [
    "date",
    "episode_id",
    "tour_id",
    "medium",
    "ref_topic_parent",
    "topic",
    "q_length",
    "ref_is_policy",
]


def _inputs(frame):
    if (
        frame.empty
        or not frame["split"].eq("train").all()
        or frame[["split", "question_id", *META]].isna().any().any()
        or frame.groupby("question_id")[META].nunique().gt(1).any().any()
        or frame.groupby("episode_id")[["date", "tour_id", "medium"]]
        .nunique()
        .gt(1)
        .any()
        .any()
        or not frame.q_length.gt(0).all()
        or not pd.api.types.is_bool_dtype(frame.ref_is_policy)
    ):
        raise ValueError("Need consistent TRAIN episode and question metadata")
    q = frame[["question_id", *META]].drop_duplicates("question_id").copy()
    q["date"] = pd.to_datetime(q.date, utc=True).dt.normalize()
    return q


def _quantile(means, sd, w, p):
    return brentq(
        lambda z: w @ ndtr((z - means) / sd) - p,
        np.min(means - 10 * sd),
        np.max(means + 10 * sd),
    )


class HouseModel:
    """Gaussian random effects, Laplace conditional on half-normal scale nodes."""

    def _cov(self, q):
        train = self.train
        years = q.date.dt.year.to_numpy() - self.start
        age = train.date.dt.year.to_numpy() - self.start
        k = 1.5**2 + 0.25**2 * np.minimum.outer(years, age)
        var = 1.5**2 + 0.25**2 * years
        for field, sd in [
            ("tour_id", 0.5),
            ("episode_id", 0.5),
            ("ref_topic_parent", 0.5),
            ("topic", 0.25),
        ]:
            k += sd**2 * np.equal.outer(q[field].to_numpy(), train[field].to_numpy())
            var += sd**2

        def matrix(rows):
            return np.column_stack(
                [np.log1p(rows.q_length), rows.ref_is_policy.astype(float)]
            )

        x = matrix(train)
        scale = x.std(axis=0)
        scale[scale == 0] = 1
        z = (matrix(q) - x.mean(axis=0)) / scale
        k += 0.5**2 * (z @ ((x - x.mean(axis=0)) / scale).T)
        return k, var + 0.5**2 * (z * z).sum(axis=1)

    def fit(self, rows):
        self.ready = False
        q = _inputs(rows)
        if not rows.sign.isin([-1, 0, 1]).all() or not rows.source_id.is_unique:
            raise ValueError("Require one identified source per sign")
        self.train = q
        self.start = q.date.dt.year.min()
        y = (
            rows.sign.lt(0)
            .groupby(rows.question_id)
            .mean()
            .loc[q.question_id]
            .to_numpy()
        )
        self.media = np.unique(q.medium)
        m = len(self.media)
        if m < 2:
            raise ValueError("At least two media required for contrasts")
        self.center = np.eye(m) - 1 / m
        design = np.equal.outer(q.medium.to_numpy(), self.media).astype(float)
        base, _ = self._cov(q)
        self.cross = self.center @ design.T
        kernel = design @ self.cross
        nodes, weights = roots_hermitenorm(32)
        self.components = []
        logs = []
        means = []
        errors = []
        for node, weight in zip(nodes[16:], weights[16:], strict=True):
            s2 = (0.5 * node) ** 2
            evidence, alpha, system = HierarchicalNegativity._laplace(
                base + s2 * kernel, y
            )
            cross = s2 * self.cross
            post = s2 * self.center - cross @ np.linalg.solve(system, cross.T)
            means.append(cross @ alpha)
            errors.append(np.sqrt(np.maximum(np.diag(post), 1e-15)))
            logs.append(np.log(weight) + evidence)
            self.components.append((s2, alpha, system))
        self.weights = softmax(logs)
        self.effects = pd.DataFrame(
            {"medium": self.media, "log_odds": self.weights @ np.array(means)}
        )
        for key, p in [("low", 0.025), ("high", 0.975)]:
            self.effects[key] = [
                _quantile(a, b, self.weights, p)
                for a, b in zip(np.array(means).T, np.array(errors).T, strict=True)
            ]
        self.effects["pooled"] = (self.effects.low <= 0) & (self.effects.high >= 0)
        self.effects["episodes"] = (
            q.groupby("medium").episode_id.nunique().loc[self.media].to_numpy()
        )
        self.ready = True
        return self

    def predict_neg(self, questions):
        if not getattr(self, "ready", False):
            raise RuntimeError("Fit a TRAIN prefix first")
        q = _inputs(questions)
        if (
            len(q) != len(questions)
            or q.date.min() <= self.train.date.max()
            or q.episode_id.isin(self.train.episode_id).any()
            or q.question_id.isin(self.train.question_id).any()
        ):
            raise ValueError("Only distinct questions in strictly later TRAIN episodes")
        base, var = self._cov(q)
        known = np.equal.outer(q.medium.to_numpy(), self.media).astype(float)
        known[:, self.effects.pooled.to_numpy()] = 0
        cross = known @ self.cross
        prior = (known @ self.center * known).sum(axis=1)
        nodes, weights = roots_hermitenorm(24)
        p = np.zeros(len(q))
        for weight, (s2, alpha, system) in zip(
            self.weights, self.components, strict=True
        ):
            k = base + s2 * cross
            v = var + s2 * prior - (k * np.linalg.solve(system, k.T).T).sum(axis=1)
            logits = (k @ alpha)[:, None] + np.sqrt(np.maximum(0, v))[:, None] * nodes
            p += weight * (expit(logits) @ weights) / weights.sum()
        return p


def _compare(fit, valid):
    from .drift import DriftTwin

    drift = DriftTwin()
    drift.fit(fit[["episode_id", "question_id", "date", "stance", "q_format"]])
    q = valid[["question_id", "split", "q_format", *META]].drop_duplicates(
        "question_id"
    )
    baseline = drift.predict_neg(q)
    model = HouseModel().fit(fit) if fit.medium.nunique() > 1 else None
    p = model.predict_neg(q) if model is not None else baseline
    idx = pd.Index(q.question_id).get_indexer(valid.question_id)
    return valid[
        ["source_id", "episode_id", "tour_id", "question_id", "sign", "weight"]
    ].assign(drift=baseline[idx], house=p[idx], fit_end=fit.date.max()), model


def _loss(rows, model):
    p = rows[model].to_numpy()
    return -np.log(np.maximum(np.where(rows.sign < 0, p, 1 - p), 1e-15))


def _tour_draws(rows, values):
    from .score import cluster_weights

    w = cluster_weights(rows.tour_id, draws=1000, seed=0) * rows.weight.to_numpy()
    return (w @ values) / w.sum(axis=1)


def nested_house_cv(rows):
    """Prospective TRAIN challenger only. Retain drift within one inner SE."""
    from .cv import folds
    from .primary import _check_rows

    _inputs(rows)
    _check_rows(rows)
    if rows.groupby("question_id").q_format.nunique(dropna=False).gt(1).any():
        raise ValueError("Inconsistent prior format")
    outer = []
    effects = []
    for fold, (train, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        inner = pd.concat(
            [_compare(f, v)[0] for f, v in folds(train, train.date)], ignore_index=True
        )
        choose = False
        if inner.tour_id.nunique() >= 2:
            challenger = _loss(inner, "house")
            gain = np.average(_loss(inner, "drift") - challenger, weights=inner.weight)
            choose = gain > _tour_draws(inner, challenger).std(ddof=1)
        result, model = _compare(train, valid)
        if model is not None:
            effects.append(model.effects.assign(fold=fold, fit_end=train.date.max()))
        choice = "house" if choose and model is not None else "drift"
        outer.append(result.assign(fold=fold, choice=choice, selected=result[choice]))
    oof = pd.concat(outer, ignore_index=True)
    diff = _loss(oof, "selected") - _loss(oof, "drift")
    low, high = (
        np.quantile(_tour_draws(oof, diff), [0.025, 0.975])
        if oof.tour_id.nunique() >= 2
        else (np.nan, np.nan)
    )
    comparison = {
        "delta": float(np.average(diff, weights=oof.weight)),
        "low": low,
        "high": high,
        "tours": oof.tour_id.nunique(),
    }
    return (
        oof,
        pd.concat(effects, ignore_index=True) if effects else pd.DataFrame(),
        comparison,
    )
