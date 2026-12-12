"""C8 hierarchical logistic challenger with drift as a prior-only feature."""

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

    # Fixed in advance. Zero represents a stable intercept. Fit only on
    # the current training prefix, never on outer validation scores.
    annual_sd_grid = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0)

    def __init__(self, question_features=()):
        self.features = tuple(question_features)
        if any(not col.startswith("q_") for col in self.features):
            raise ValueError("use only q_ columns computed from host questions")
        self.ready = False

    def _features(self, frame):
        # The training column uses each row's own cutoff, even in an outer fit.
        columns = [self.drift.predict_neg(frame)]
        for col in self.features:
            if col in self.categories:
                tags = _tags(frame, col)
                columns.extend(tags == tag for tag in self.categories[col])
            else:
                columns.append(frame[col].to_numpy(dtype=float))
        x = np.column_stack(columns)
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

    def _kernel(self, design, annual_sd):
        days, x, domain, medium, episode = design
        train, features, domains, formats, episodes = self.training
        years = days.dt.year.to_numpy() - self.start
        train_years = train.dt.year.to_numpy() - self.start
        # Independent standard deviations in log-odds units. The minimum
        # elapsed year gives the covariance of accumulated walk innovations.
        cov = 1.5**2 + annual_sd**2 * np.minimum.outer(years, train_years)
        diag = 1.5**2 + annual_sd**2 * years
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
        if "question_id" in records:
            # A fractional Bernoulli target is the mean label loss per question.
            groups = records.groupby("question_id", sort=False)
            fields = [
                *self.features,
                *[
                    key
                    for key in ("domain", "format", "q_domain", "q_format")
                    if key in records
                ],
            ]
            if fields and groups[fields].nunique(dropna=False).gt(1).any().any():
                raise ValueError("inconsistent features within a question")
            y = (
                (records.stance < 0)
                .groupby(records.question_id, sort=False)
                .mean()
                .to_numpy()
            )
            records = records.drop_duplicates("question_id")
        else:
            y = (records.stance.to_numpy() < 0).astype(float)
        self.categories = {
            col: sorted(set(_tags(records, col)) - {""})
            for col in self.features
            if not pd.api.types.is_numeric_dtype(records[col])
        }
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
        best = -np.inf
        self.log_evidence = {}
        for sd in self.annual_sd_grid:
            k, _ = self._kernel(self.training, sd)
            evidence, alpha, system = self._laplace(k, y)
            self.log_evidence[sd] = evidence
            if evidence > best:
                best = evidence
                self.annual_sd = sd
                self.alpha = alpha
                self.system = system
        self.ready = True

    @staticmethod
    def _laplace(k, y, weights=1.0):
        """Laplace log marginal likelihood, valid even for a singular prior."""
        f = np.zeros(len(y))
        for _ in range(50):
            p = _sigmoid(f)
            w = np.maximum(weights * p * (1 - p), 1e-12)
            system = k + np.diag(1 / w)
            alpha = np.linalg.solve(system, f + weights * (y - p) / w)
            updated = k @ alpha
            if np.max(np.abs(updated - f)) < 1e-8:
                # log|I + sqrt(W) K sqrt(W)| = log|K + W^-1| + log|W|.
                logdet = (
                    2 * np.log(np.linalg.cholesky(system).diagonal()).sum()
                    + np.log(w).sum()
                )
                likelihood = (weights * y) @ updated - (
                    weights * np.logaddexp(0, updated)
                ).sum()
                evidence = likelihood - 0.5 * (updated @ alpha + logdet)
                return float(evidence), alpha, system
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
        cross, variance = self._kernel(design, self.annual_sd)
        return _predict_logistic(cross, variance, self.alpha, self.system)


def _predict_logistic(cross, variance, alpha, system):
    """Integrate the Laplace predictive distribution with Hermite quadrature."""
    variance = variance - (cross * np.linalg.solve(system, cross.T).T).sum(axis=1)
    nodes, weights = np.polynomial.hermite.hermgauss(24)
    logits = (cross @ alpha)[:, None] + np.sqrt(2 * np.maximum(variance, 0))[
        :, None
    ] * nodes
    return _sigmoid(logits) @ weights / np.sqrt(np.pi)
