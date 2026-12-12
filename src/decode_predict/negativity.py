"""C8 hierarchical logistic challenger. Independent of the drift baseline."""

import numpy as np
import pandas as pd

from .drift import DriftTwin, _tags


def _sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


class HierarchicalNegativity:
    """Gaussian year walk, random intercepts and pre-answer question slopes.

    The Gaussian prior is represented by its covariance over observations.
    Laplace inference integrates new episode effects instead of fitting them
    to the answers being forecast.
    """

    name = "hierarchical-negativity"

    def __init__(self, question_features=()):
        self.features = tuple(question_features)
        if any(not col.startswith("q_") for col in self.features):
            raise ValueError("use only q_ columns computed from host questions")
        self.ready = False

    def _features(self, frame):
        # The training column uses each row's own cutoff, even in an outer fit.
        question = frame.loc[:, list(self.features)].to_numpy(dtype=float)
        x = np.column_stack((self.drift.predict_neg(frame), question))
        if not np.isfinite(x).all():
            raise ValueError("nonfinite question feature")
        return x

    def _design(self, frame, x):
        days = pd.to_datetime(frame.date, utc=True).dt.normalize()
        if days.isna().any() or frame.episode_id.isna().any():
            raise ValueError("missing date or episode")
        return (
            days,
            (x - self.center) / self.scale,
            _tags(frame, "domain"),
            _tags(frame, "format"),
            frame.episode_id.to_numpy(copy=True),
        )

    def _kernel(self, design):
        days, x, domain, medium, episode = design
        train, features, domains, formats, episodes = self.training
        years = days.dt.year.to_numpy() - self.start
        train_years = train.dt.year.to_numpy() - self.start
        # Independent standard deviations in log-odds units. The minimum
        # elapsed year gives the covariance of accumulated walk innovations.
        cov = 1.5**2 + 0.25**2 * np.minimum.outer(years, train_years)
        diag = 1.5**2 + 0.25**2 * years
        cov += 0.5**2 * (x @ features.T)
        diag += 0.5**2 * (x**2).sum(axis=1)
        for query, history, sd in (
            (domain, domains, 0.75),
            (medium, formats, 0.5),
            (episode, episodes, 0.75),
        ):
            present = query != ""
            cov += sd**2 * (np.equal.outer(query, history) & present[:, None])
            diag += sd**2 * present
        return cov, diag

    def fit(self, records):
        self.ready = False
        if (
            records.empty
            or not records.stance.isin(range(-2, 3)).all()
            or ("split" in records and not records.split.isin(["train"]).all())
        ):
            raise ValueError("expected training stances")
        self.drift = DriftTwin()
        self.drift.fit(records)
        x = self._features(records)
        self.center = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.training = self._design(records, x)
        days = self.training[0]
        if days.groupby(records.episode_id).nunique().gt(1).any():
            raise ValueError("episode spans dates")
        self.start = days.dt.year.min()
        self.end = days.max()
        k, _ = self._kernel(self.training)
        y = (records.stance.to_numpy() < 0).astype(float)
        f = np.zeros(len(y))
        for _ in range(50):
            p = _sigmoid(f)
            w = np.maximum(p * (1 - p), 1e-12)
            system = k + np.diag(1 / w)
            alpha = np.linalg.solve(system, f + (y - p) / w)
            updated = k @ alpha
            if np.max(np.abs(updated - f)) < 1e-8:
                self.alpha = alpha
                self.system = system
                self.ready = True
                return
            f = updated
        raise RuntimeError("logistic posterior mode did not converge")

    def predict_neg(self, questions):
        if not self.ready:
            raise RuntimeError("fit first")
        design = self._design(questions, self._features(questions))
        if (design[0] <= self.end).any() or np.isin(
            design[-1], self.training[-1]
        ).any():
            raise ValueError("forecast only new episodes after training")
        cross, variance = self._kernel(design)
        variance -= (cross * np.linalg.solve(self.system, cross.T).T).sum(axis=1)
        nodes, weights = np.polynomial.hermite.hermgauss(24)
        logits = (cross @ self.alpha)[:, None] + np.sqrt(2 * np.maximum(variance, 0))[
            :, None
        ] * nodes
        return _sigmoid(logits) @ weights / np.sqrt(np.pi)
