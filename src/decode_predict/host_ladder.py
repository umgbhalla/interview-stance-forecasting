"""Additional C9 host baselines on the frozen TRAIN question folds."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .cv import folds
from .primary import KEYS, _check_rows
from .rule_paths import RULES, rule_forecast
from .tabular import _estimator


def _columns(rows):
    flag = "ref_is_policy" if "ref_is_policy" in rows else "q_controversy"
    return ["question_id", "episode_id", "date", "topic", "q_length", flag]


HISTORY = [
    "last_neg",
    "last_zero",
    "topic_neg",
    "topic_zero",
    "prior_neg",
    "prior_zero",
    "topic_count",
    "days_since_topic",
]


def _history(bank, questions):
    flag = _columns(questions)[-1]
    rows = []
    for q in questions.itertuples():
        prior = bank[(bank.date < q.date) & (bank.episode_id != q.episode_id)]
        topic = prior[prior.topic == q.topic]
        global_mean = prior[["neg", "zero"]].mean().fillna(1 / 3).tolist()
        if topic.empty:
            last = mean = global_mean
            age = 0
        else:
            recent = topic[topic.date == topic.date.max()]
            last = recent[["neg", "zero"]].mean().tolist()
            mean = topic[["neg", "zero"]].mean().tolist()
            age = (pd.Timestamp(q.date) - pd.Timestamp(topic.date.max())).days
        rows.append(
            [
                *last,
                *mean,
                *global_mean,
                len(topic),
                age,
                q.q_length,
                float(getattr(q, flag)),
            ]
        )
    return pd.DataFrame(
        rows, columns=[*HISTORY, "length", flag.removeprefix("q_")], dtype=float
    )


def _normalize(p):
    p = np.maximum(p, 0.01)
    return p / p.sum(axis=1, keepdims=True)


def forecasts(fit, questions, checkpoint):
    train = fit[_columns(fit)].drop_duplicates("question_id").reset_index(drop=True)
    labels = (
        pd.crosstab(fit.question_id, fit.sign, normalize="index")
        .reindex(index=train.question_id, columns=[-1, 0, 1], fill_value=0)
        .to_numpy()
    )
    bank = train.assign(neg=labels[:, 0], zero=labels[:, 1])
    x = _history(bank, train)
    test = _history(bank, questions)
    last = test[["last_neg", "last_zero"]].to_numpy()
    yield "last-stance", _normalize(np.c_[last, 1 - last.sum(axis=1)]), None
    yield (
        "long-run-mean",
        _normalize(np.tile(labels.mean(axis=0), (len(test), 1))),
        None,
    )
    scaler = StandardScaler().fit(x[HISTORY])
    ridge = Ridge(alpha=1).fit(scaler.transform(x[HISTORY]), labels)
    yield "ridge", _normalize(ridge.predict(scaler.transform(test[HISTORY]))), None
    for name in RULES:
        yield name, *rule_forecast(name, x, test, labels)
    classes, y = np.unique(labels.argmax(axis=1), return_inverse=True)
    for name in ("random-forest", "gbt", "tabpfn"):
        p = np.zeros((len(test), 3))
        if len(classes) == 1:
            p[:, classes[0]] = 1
        else:
            model = (
                GradientBoostingClassifier(random_state=0)
                if name == "gbt"
                else _estimator(name, checkpoint)
            )
            model.fit(x.to_numpy(), y)
            p[:, classes] = model.predict_proba(test.to_numpy())
        yield name, _normalize(p), None


def ladder_cv(rows, checkpoint):
    _check_rows(rows)
    columns = _columns(rows)
    if (
        rows[columns].isna().any().any()
        or rows.groupby("question_id")[columns[1:]].nunique().gt(1).any().any()
    ):
        raise ValueError("inconsistent question inputs")
    results = []
    for fold, (fit, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        q = valid[columns].drop_duplicates("question_id").reset_index(drop=True)
        rates = fit.groupby("stance").weight.sum().reindex(range(-2, 3), fill_value=0)
        levels = np.array(
            [-2 if rates[-2] > rates[-1] else -1, 0, 2 if rates[2] > rates[1] else 1]
        )
        for name, p, paths in forecasts(fit, q, checkpoint):
            call = p.argmax(axis=1)
            predictions = q[["question_id"]].assign(
                model=name,
                fold=fold,
                fit_end=fit.date.max(),
                p_neg=p[:, 0],
                p_zero=p[:, 1],
                p_pos=p[:, 2],
                pred_sign=call - 1,
                pred_stance=levels[call],
                abstention_reason="",
                rule_path=paths,
            )
            results.append(
                valid[KEYS].merge(predictions, on="question_id", validate="many_to_one")
            )
    return pd.concat(results, ignore_index=True)
