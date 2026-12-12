"""TRAIN framing additions to the frozen Affleck P3 and P10 comparisons."""

import hashlib
import json

import numpy as np
import pandas as pd

from .dynamic_paths import _kernel
from .negativity import HierarchicalNegativity, _predict_logistic
from .score import cluster_weights

FIELDS = {
    "invites": ["negative", "neutral", "positive"],
    "tone": ["hostile", "neutral", "warm"],
    "qtype": ["opinion", "story", "fact", "none"],
}
PIN = "b9b14498afd1721684e9dc56137ca7a84c9e6b036ba499a9ddd4b5c7d36a4542"
KEYS = ["parent", "leaf", "occasion", *FIELDS]


def attach(rows, folder, topics):
    records = []
    for i in range(1, 8):
        records.extend(
            json.loads((folder / f"batch-{i:03}" / "final.json").read_text())
        )
    records.sort(key=lambda r: r["question_id"])
    raw = json.dumps(
        records, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Framing release changed")
    frame = pd.DataFrame(records).set_index("question_id", verify_integrity=True)
    if len(frame) != 347 or set(frame.index) != {
        q["question_id"] for q in json.loads(topics.read_text())
    }:
        raise ValueError("Unexpected TRAIN questions")
    result = rows.join(frame[list(FIELDS)], on="question_id", validate="many_to_one")
    if not result.split.eq("train").all() or any(
        not result[k].isin(v).all() for k, v in FIELDS.items()
    ):
        raise ValueError("Invalid framing join")
    return result


def design(rows):
    return rows.rename(
        columns={"ref_topic_parent": "parent", "ref_topic_leaf": "leaf"}
    )[KEYS].reset_index(drop=True)


def covariance(train, query):
    k, d = _kernel(train, query, walk=False)
    for field in FIELDS:
        k += 0.25 * np.equal.outer(query[field].to_numpy(), train[field].to_numpy())
    return k, d + 0.25 * len(FIELDS)


class FramedP3:
    def __init__(self, fit):
        if not fit.split.eq("train").all() or fit.empty:
            raise ValueError("Require TRAIN prefix")
        self.cells = (
            design(fit)
            .assign(
                mass=fit.weight.to_numpy(), neg=(fit.weight * fit.sign.lt(0)).to_numpy()
            )
            .groupby(KEYS, as_index=False)[["mass", "neg"]]
            .sum()
        )
        k, _ = covariance(self.cells, self.cells)
        _, self.alpha, self.system = HierarchicalNegativity._laplace(
            k, (self.cells.neg / self.cells.mass).to_numpy(), self.cells.mass.to_numpy()
        )

    def predict(self, queries):
        return _predict_logistic(
            *covariance(self.cells, design(queries)), self.alpha, self.system
        )

    def effects(self, questions):
        beta = {
            level: 0.25 * self.alpha[self.cells.invites.eq(level)].sum()
            for level in FIELDS["invites"]
        }
        means = {
            level: self.predict(questions.assign(invites=level)).mean()
            for level in beta
        }
        result = {}
        for ref in ["positive", "neutral"]:
            delta = beta["negative"] - beta[ref]
            result[ref] = [delta, np.exp(delta), means["negative"] - means[ref]]
        return result


def bootstrap(rows):
    questions = rows.drop_duplicates("question_id")
    point = FramedP3(rows).effects(questions)
    samples = []
    for m in cluster_weights(rows.episode_id, draws=1000, seed=0):
        fit = rows.assign(weight=rows.weight * m).loc[m > 0]
        samples.append(FramedP3(fit).effects(questions))
    result = {}
    for ref, values in point.items():
        bounds = np.quantile([s[ref] for s in samples], [0.025, 0.975], axis=0)
        result[ref] = {
            name: [value, *bounds[:, i]]
            for i, (name, value) in enumerate(
                zip(
                    ["log_odds", "odds_ratio", "probability_difference"],
                    values,
                    strict=True,
                )
            )
        }
    return result


def forest_inputs(fit, valid):
    from .court_trees import inputs

    x, z, y, w = inputs(fit, valid)

    def indicators(rows):
        return pd.get_dummies(
            rows[list(FIELDS)].reset_index(drop=True), prefix_sep="=", dtype=float
        )

    extra = indicators(fit)
    test = indicators(valid).reindex(columns=extra.columns, fill_value=0.0)
    return pd.concat([x, extra], axis=1), pd.concat([z, test], axis=1), y, w
