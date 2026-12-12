"""Nested, strictly forward selection on masked host questions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .cv import folds
from .drift import DriftTwin
from .host_features import KNN_COLUMNS, knn_negativity
from .score import cluster_weights

GRID = (0.01, 0.1, 1.0)
COVERAGE = 0.80
TAGS = ["q_target_type", "q_relationship", "q_framing", "q_format"]
INPUTS = [*KNN_COLUMNS, "topic", *TAGS, "q_length", "q_controversy"]
KEYS = ["source_id", "question_id", "episode_id", "date", "sign", "stance", "weight"]


def _check_rows(rows):
    # Include the last validation block, which never reaches a prefix fit.
    grouped = rows.groupby("question_id")
    if (
        ("split" in rows and not rows.split.eq("train").all())
        or rows[KEYS].isna().any().any()
        or not rows.source_id.is_unique
        or not rows.sign.eq(np.sign(rows.stance)).all()
        or not rows.stance.isin(range(-2, 3)).all()
        or grouped[["episode_id", "date"]].nunique().gt(1).any().any()
        or not np.allclose(rows.weight, 1 / grouped.source_id.transform("size"))
    ):
        raise ValueError(
            "expected complete training questions and unit question weights"
        )


def _questions(rows):
    return rows[INPUTS].drop_duplicates("question_id").reset_index(drop=True)


def _expand(rows, questions):
    # One forecast per question, mapped back to its possibly conflicting labels.
    return pd.Index(questions.question_id).get_indexer(rows.question_id)


class Prefix:
    """Fit every encoder and label-dependent feature inside one training prefix."""

    inputs = INPUTS
    tags = TAGS
    indicator = "q_controversy"

    def __init__(self, train):
        if (
            "split" in train and not train.split.eq("train").all()
        ) or not train.sign.eq(np.sign(train.stance)).all():
            raise ValueError("expected training stance signs")
        self.history = train[self.inputs + ["sign"]].copy()
        self.end = train.date.max()
        self.drift = DriftTwin()
        self.drift.fit(
            train[["episode_id", "question_id", "date", "stance", "q_format"]]
        )
        q = train[self.inputs].drop_duplicates("question_id").reset_index(drop=True)
        numeric = self.numeric(q)
        self.scaler = StandardScaler().fit(numeric)
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            q[self.tags]
        )
        x = self.matrix(q, numeric)[_expand(train, q)]
        # Half an observation per sign at the feature origin keeps rare or
        # absent classes finite, even if a prefix has only one observed sign.
        x = np.vstack([x, np.zeros((3, x.shape[1]))])
        y = np.r_[train.sign.to_numpy(), [-1, 0, 1]]
        w = np.r_[train.weight.to_numpy(), [0.5] * 3]
        self.models = {}
        for c in GRID:
            model = LogisticRegression(
                C=c, penalty="l2", solver="lbfgs", max_iter=2000, random_state=0
            )
            model.fit(x, y, sample_weight=w)
            if model.n_iter_.max() == model.max_iter:
                raise RuntimeError("logistic fit did not converge")
            self.models[c] = model

    def numeric(self, q):
        base = self.drift.predict_neg(q)
        neighbors = knn_negativity(
            self.history[[*KNN_COLUMNS, "sign"]], q[KNN_COLUMNS], k=5
        )
        # Each earlier question contributes one fractional vote. Pool sparse
        # groups toward the query's own prior-only base rate.
        bank = (
            self.history.assign(neg=self.history.sign.lt(0))
            .groupby("question_id", as_index=False)
            .agg(
                date=("date", "first"),
                episode_id=("episode_id", "first"),
                topic=("topic", "first"),
                q_target_type=("q_target_type", "first"),
                neg=("neg", "mean"),
            )
        )
        eligible = (bank.date.to_numpy()[None, :] < q.date.to_numpy()[:, None]) & (
            bank.episode_id.to_numpy()[None, :] != q.episode_id.to_numpy()[:, None]
        )

        def shrink(col):
            match = eligible & (
                bank[col].to_numpy()[None, :] == q[col].to_numpy()[:, None]
            )
            return (match @ bank.neg.to_numpy() + 5 * base) / (match.sum(axis=1) + 5)

        return np.column_stack(
            (
                base,
                shrink("topic"),
                shrink("q_target_type"),
                np.where(np.isnan(neighbors), base, neighbors),
                np.log1p(q.q_length),
                q[self.indicator].astype(float),
            )
        )

    def matrix(self, q, numeric):
        return np.column_stack(
            (self.scaler.transform(numeric), self.encoder.transform(q[self.tags]))
        )

    def forecast(self, questions):
        q = questions[self.inputs]
        if (
            not q.question_id.is_unique
            or not q.date.gt(self.end).all()
            or q.episode_id.isin(self.history.episode_id).any()
            or q.question_id.isin(self.history.question_id).any()
        ):
            raise ValueError("expected distinct questions in later episodes")
        x = self.matrix(q, self.numeric(q))
        rates = self.drift.predict_stance_proba(q)
        probs = {"drift": self.drift.predict_proba(q)}
        probs.update({c: model.predict_proba(x) for c, model in self.models.items()})
        return probs, rates


@dataclass(frozen=True)
class Decision:
    choice: str | float
    threshold: float
    tau: float


def calibrate(rows, probabilities, choice):
    """Tune the negative decision and acceptance cutoffs on inner OOF only."""
    y = rows.sign.to_numpy() < 0
    w = rows.weight.to_numpy()
    p = probabilities[:, 0]
    threshold = 0.5
    if y.any() and (~y).any():

        def quality(t):
            return (
                np.average(p[y] >= t, weights=w[y])
                + np.average(p[~y] < t, weights=w[~y])
            ) / 2

        threshold = max([i / 100 for i in range(50, 9, -5)], key=quality)
    confidence = probabilities[~rows.question_id.duplicated(), :].max(axis=1)
    tau = np.sort(confidence)[
        len(confidence) - int(np.ceil(COVERAGE * len(confidence)))
    ]
    return Decision(choice, threshold, float(tau))


def select(train):
    """Three inner validation windows. Order candidates from simplest to richest."""
    _check_rows(train)
    parts = []
    predictions = {key: [] for key in ("drift", *GRID)}
    for fit, valid in folds(train, train.date):
        q = _questions(valid)
        probs, _ = Prefix(fit).forecast(q)
        for key, p in probs.items():
            predictions[key].append(p[_expand(valid, q)])
        parts.append(valid[KEYS])
    rows = pd.concat(parts, ignore_index=True)
    probs = {key: np.vstack(p) for key, p in predictions.items()}
    weights = cluster_weights(rows.episode_id) * rows.weight.to_numpy()
    scores = {}
    for key, p in probs.items():
        losses = -np.log(
            np.maximum(np.where(rows.sign < 0, p[:, 0], 1 - p[:, 0]), 1e-15)
        )
        means = (weights @ losses) / weights.sum(axis=1)
        scores[key] = {
            "loss": float(np.average(losses, weights=rows.weight)),
            "se": float(means.std(ddof=1)),
        }

    def simplest(keys):
        best = min(keys, key=lambda key: scores[key]["loss"])
        limit = scores[best]["loss"] + scores[best]["se"]
        return next(key for key in keys if scores[key]["loss"] <= limit)

    choices = {
        "drift": "drift",
        "logistic": simplest(GRID),
        "selected": simplest(list(scores)),
    }
    decisions = {
        name: calibrate(rows, probs[key], key) for name, key in choices.items()
    }
    return decisions, scores


def decide(policy, p, rates):
    sign = np.where(p[:, 0] >= policy.threshold, -1, np.where(p[:, 1] >= p[:, 2], 0, 1))
    # Resolve intensity within the chosen sign using only prior drift rates.
    stance = np.where(
        sign < 0,
        np.where(rates[:, 0] > rates[:, 1], -2, -1),
        np.where(sign > 0, np.where(rates[:, 4] > rates[:, 3], 2, 1), 0),
    )
    accepted = p.max(axis=1) >= policy.tau
    return pd.DataFrame(
        {
            "p_neg": p[:, 0],
            "p_zero": p[:, 1],
            "p_pos": p[:, 2],
            "pred_sign": np.where(accepted, sign, 3),
            "pred_stance": stance,
            "threshold": policy.threshold,
            "tau": policy.tau,
            "abstention_reason": np.where(
                accepted, "", "below inner confidence cutoff"
            ),
        }
    )


def nested_cv(rows):
    _check_rows(rows)
    forecasts = []
    selection = []
    for fold, (train, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        decisions, scores = select(train)
        q = _questions(valid)
        probs, rates = Prefix(train).forecast(q)
        for key, score in scores.items():
            selection.append(
                {
                    "fold": fold,
                    "fit_end": train.date.max(),
                    "candidate": str(key),
                    **score,
                    "selected": key == decisions["selected"].choice,
                }
            )
        for name, policy in decisions.items():
            output = decide(policy, probs[policy.choice], rates)
            aligned = output.iloc[_expand(valid, q)].reset_index(drop=True)
            forecasts.append(
                valid[KEYS]
                .join(aligned)
                .assign(
                    fold=fold,
                    model=name,
                    choice=str(policy.choice),
                    fit_end=train.date.max(),
                )
            )
    return pd.concat(forecasts, ignore_index=True), pd.DataFrame(selection)


@dataclass
class FrozenModel:
    """Decision and fitted parameters selected without future labels."""

    fit: Prefix | DriftTwin
    policy: Decision
    end: str

    def predict(self, questions):
        if not questions.date.gt(self.end).all() or not questions.question_id.is_unique:
            raise ValueError("expected distinct questions after the training cutoff")
        if isinstance(self.fit, DriftTwin):
            q = questions[["episode_id", "date", "q_format"]]
            if q.episode_id.isin(self.fit.ids).any():
                raise ValueError("overlap with training episodes")
            return decide(
                self.policy, self.fit.predict_proba(q), self.fit.predict_stance_proba(q)
            )
        probs, rates = self.fit.forecast(questions)
        return decide(self.policy, probs[self.policy.choice], rates)


def freeze(train, decisions):
    fit = Prefix(train)
    c = decisions["logistic"].choice
    fit.models = {c: fit.models[c]}
    challenger = FrozenModel(fit, decisions["logistic"], fit.end)
    primary = (
        FrozenModel(fit.drift, decisions["drift"], fit.end)
        if decisions["selected"].choice == "drift"
        else challenger
    )
    return primary, challenger


def coverage_matched(predictions):
    """Descriptive operating point only. Never feed outer ranks back into fitting."""
    parts = []
    for _, rows in predictions.groupby("model"):
        scores = rows[["p_neg", "p_zero", "p_pos"]].max(axis=1)
        # Stable tie break by question ID. Equivalent questions share one decision.
        ranked = (
            scores.groupby(rows.question_id)
            .first()
            .sort_values(ascending=False, kind="stable")
        )
        keep = ranked.index[: round(COVERAGE * len(ranked))]
        accepted = rows.question_id.isin(keep)
        parts.append(
            rows.assign(
                pred_sign=np.where(accepted, np.sign(rows.pred_stance), 3),
                abstention_reason=np.where(accepted, "", "below matched coverage rank"),
            )
        )
    return pd.concat(parts, ignore_index=True)
