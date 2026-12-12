"""One-person, fixed-discrimination IRT with a question regression and year walk."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import paths
from .cv import folds
from .dynamic_paths import p3, p4
from .negativity import HierarchicalNegativity as Laplace
from .negativity import _predict_logistic

TEXT_SD = (0.25, 0.5, 1.0)
EFFECTS = {
    "ref_topic_parent": 0.75,
    "ref_topic_leaf": 0.5,
    "occasion": 0.5,
    "episode_id": 0.5,
    "medium": 0.5,
}
INITIAL_SD = 1.5


class IdealPoint:
    """Latent Gaussian logit covariance, with one unit of mass per question."""

    def __init__(self, fit, text_sd):
        paths.check(fit)
        self.text_sd = text_sd
        q = fit.drop_duplicates("question_id").reset_index(drop=True)
        self.q = q[paths.QUERY].copy()
        self.start = int(q.date.min()[:4])
        self.end = q.date.max()
        self.age = self.years(q)
        emb = np.stack(q.q_embedding)
        rank = min(32, len(q) - 1, emb.shape[1])
        if rank < 1:
            raise ValueError("Need two distinct questions")
        self.pca = PCA(n_components=rank, svd_solver="full").fit(emb)
        self.scaler = StandardScaler().fit(self.pca.transform(emb))
        self.x = self.project(q)
        negative = (
            fit.sign.lt(0)
            .groupby(fit.question_id)
            .mean()
            .reindex(q.question_id)
            .to_numpy()
        )
        fixed = self.effects(q, self.x)
        walk = np.minimum.outer(self.age, self.age)
        # The existing annual SD grid includes the static-intercept boundary.
        best = -np.inf
        for sd in Laplace.annual_sd_grid:
            evidence, alpha, system = Laplace._laplace(
                fixed + sd**2 * walk, negative, np.ones(len(q))
            )
            if evidence > best:
                best = evidence
                self.innovation_variance = sd**2
                self.alpha = alpha
                self.system = system

    def years(self, q):
        return q.date.str[:4].astype(int).to_numpy() - self.start

    def project(self, q):
        z = self.scaler.transform(self.pca.transform(np.stack(q.q_embedding)))
        return self.text_sd * z / np.sqrt(z.shape[1])

    def effects(self, q, z):
        """Return prior covariance to TRAIN. A new episode has no shared offset."""
        cov = INITIAL_SD**2 + z @ self.x.T
        for field, sd in EFFECTS.items():
            same = np.equal.outer(q[field].to_numpy(), self.q[field].to_numpy())
            if field == "ref_topic_leaf":
                same &= q.ref_topic_leaf.ne(q.ref_topic_parent).to_numpy()[:, None]
                same &= np.equal.outer(
                    q.ref_topic_parent.to_numpy(), self.q.ref_topic_parent.to_numpy()
                )
            cov += sd**2 * same
        return cov

    def covariance(self, q):
        age = self.years(q)
        z = self.project(q)
        cross = self.effects(q, z) + self.innovation_variance * np.minimum.outer(
            age, self.age
        )
        # Include episode variance even with zero shared episodes. Integrate
        # future annual shocks and unseen category offsets by the same rule.
        diag = INITIAL_SD**2 + (z * z).sum(axis=1) + self.innovation_variance * age
        diag += sum(sd**2 for sd in EFFECTS.values())
        diag -= (
            EFFECTS["ref_topic_leaf"] ** 2
            * q.ref_topic_leaf.eq(q.ref_topic_parent).to_numpy()
        )
        return cross, diag

    def predict(self, q):
        if (
            q.date.min() <= self.end
            or q.episode_id.isin(self.q.episode_id).any()
            or q.question_id.isin(self.q.question_id).any()
        ):
            raise ValueError("Expect disjoint questions and episodes after fit end")
        cross, diag = self.covariance(q)
        return _predict_logistic(cross, diag, self.alpha, self.system)


def select(fit, cfg):
    """Preserve original P6 membership. Consider P8 separately before the stack."""
    plugins = {"P3": p3, "P4": p4}
    groups = {
        "P1": [f"P1.{k}" for k in cfg["P1"]["k"]],
        "P2": [f"P2.{c}" for c in cfg["P2"]["C"]],
        "P3": ["P3"],
        "P4": ["P4"],
    }
    inner = []
    for train, valid in folds(fit, fit.date):
        b = paths._forecast(train, valid, cfg, plugins)
        weights = {"P0.prior": 1.0}
        if inner:
            past = pd.concat(inner, ignore_index=True)
            weights = paths._blend(past, paths._choices(past, groups))
        b["P6"] = paths._apply(b, weights)
        for sd in TEXT_SD:
            b[f"P8.{sd}"] = IdealPoint(train, sd).predict(valid)
        inner.append(b)
    history = pd.concat(inner, ignore_index=True)
    choices = paths._choices(history, groups)
    labels = {f"P8.{s}": s for s in TEXT_SD}
    p8 = paths._pick(history, list(labels))
    selected = paths._pick(history, [*paths.FLOORS, *choices.values(), p8, "P6"])
    return labels[p8], next(
        (k for k, v in choices.items() if v == selected),
        "P8" if selected == p8 else selected,
    )
