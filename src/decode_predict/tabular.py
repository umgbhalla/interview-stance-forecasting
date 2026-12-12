"""Train-only topic histories and tabular stance twins. See docs/tabular.md."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ("last", "mean", "slope", "count", "recency", "hedge_share")
HYBRID = ("quote_stance", "axis_1", "axis_2")
ORDINAL = ("fft", "corels", "rulefit")
MODELS = (
    "last-stance",
    "majority",
    "tree",
    "random-forest",
    *ORDINAL,
    "gosdt",
    "tabpfn",
)


@dataclass
class T2:
    examples: pd.DataFrame  # topic, stance and features immediately before this answer
    snapshots: pd.DataFrame  # one row per topic as of the end of training


def _features(history, day):
    if not history:
        return (0, 0, 0, 0, 0, 0)
    days, stances, hedges = np.asarray(history).T
    centered = days - days.mean()
    variance = centered @ centered
    slope = centered @ stances / variance if variance else 0
    return (
        stances[-1],
        stances.mean(),
        slope,
        len(history),
        day - days[-1],
        hedges.mean(),
    )


def _check_training(frame):
    if "split" in frame and not frame["split"].isin(["train"]).all():
        raise ValueError("expected train split only")


def build_t2(records: pd.DataFrame) -> T2:
    """Within a date, preserve input order. A row never contributes to its own features."""
    _check_training(records)
    if records.empty or not records.stance.isin(range(-2, 3)).all():
        raise ValueError("expected nonempty training records with stances -2..2")
    if (
        records.topic.isna().any()
        or records.hedge.isna().any()
        or not pd.api.types.is_bool_dtype(records.hedge)
    ):
        raise ValueError("need topic and boolean hedge")
    dates = pd.to_datetime(records.date, errors="raise")
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("training dates must be chronological")
    histories = {}
    rows = []
    for topic, day, stance, hedge in zip(
        records.topic, (dates - dates.iloc[0]).dt.days, records.stance, records.hedge
    ):
        history = histories.setdefault(topic, [])
        rows.append((topic, stance, *_features(history, day)))
        history.append((day, stance, hedge))
    final = [(topic, *_features(history, day)) for topic, history in histories.items()]
    return T2(
        pd.DataFrame(rows, columns=["topic", "stance", *FEATURES]),
        pd.DataFrame(final, columns=["topic", *FEATURES]),
    )


def _estimator(name, checkpoint):
    if name == "tree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(max_depth=3, random_state=0)
    if name == "random-forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(random_state=0)
    if name == "fft":
        from fasttrees import FastFrugalTreeClassifier

        return FastFrugalTreeClassifier(max_levels=3)
    if name == "corels":
        from corels import CorelsClassifier

        return CorelsClassifier(max_card=1, verbosity=[])
    if name == "rulefit":
        from imodels import RuleFitClassifier

        return RuleFitClassifier(random_state=0, cv=False, n_estimators=30)
    if name == "gosdt":
        from gosdt import GOSDTClassifier

        return GOSDTClassifier(depth_budget=3, worker_limit=1, time_limit=30)
    if name == "tabpfn":
        if checkpoint is None or not Path(checkpoint).is_file():
            raise FileNotFoundError("supply a local TabPFN v2 classifier checkpoint")
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier(
            device="cpu", model_path=Path(checkpoint), random_state=0
        )
    raise ValueError(name)


class TabularTwin:
    """Use hybrid=True only with precomputed, prior-only M5 columns on both T2 frames."""

    def __init__(self, model: str, *, hybrid=False, checkpoint=None):
        if model not in MODELS or (hybrid and model in ("majority", "last-stance")):
            raise ValueError(f"unsupported model: {model}")
        self.model = model
        self.name = f"hybrid-{model}" if hybrid else model
        self.columns = FEATURES + HYBRID if hybrid else FEATURES
        self.checkpoint = checkpoint
        self.ready = False

    def _matrix(self, frame):
        x = frame.loc[:, self.columns].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite T2 feature")
        if self.model in ("corels", "gosdt"):
            return (
                (x[:, None, :] > self.cuts)
                .reshape(len(x), -1)
                .astype(np.uint8, order="C")
            )
        return x

    def fit(self, records: pd.DataFrame | T2) -> None:
        self.ready = False
        table = records if isinstance(records, T2) else build_t2(records)
        _check_training(table.examples)
        _check_training(table.snapshots)
        y = table.examples.stance
        if y.empty or not y.isin(range(-2, 3)).all():
            raise ValueError("expected training stances -2..2")
        self.majority = int(y.mode().min())
        self.final = (
            table.snapshots.set_index("topic", verify_integrity=True)
            .loc[:, self.columns]
            .copy()
        )
        if (
            set(self.final.index) != set(table.examples.topic)
            or not self.final["last"].isin(range(-2, 3)).all()
        ):
            raise ValueError("expected a valid snapshot for each training topic")
        self.classes = np.unique(y.to_numpy(dtype=int))
        self.models = []
        if self.model not in ("last-stance", "majority") and len(self.classes) > 1:
            if self.model in ("corels", "gosdt"):
                self.cuts = np.quantile(
                    table.examples.loc[:, self.columns], [0.25, 0.5, 0.75], axis=0
                )
            x = self._matrix(table.examples)
            targets = [np.searchsorted(self.classes, y)]
            if self.model in ORDINAL:
                targets = [
                    (y > level).to_numpy(dtype=int) for level in self.classes[:-1]
                ]
            for target in targets:
                estimator = _estimator(self.model, self.checkpoint)
                estimator.fit(x, target)
                self.models.append(estimator)
        self.ready = True

    def predict(self, questions: pd.DataFrame) -> list[int | None]:
        if not self.ready:
            raise RuntimeError("fit first")
        topics = questions.topic
        if self.model == "last-stance":
            return [
                int(self.final.at[t, "last"]) if t in self.final.index else None
                for t in topics
            ]
        if not self.models or topics.empty:
            return [self.majority] * len(topics)
        x = self._matrix(self.final.reindex(topics, fill_value=0))
        # Binary estimators vote on each successive observed stance threshold.
        ranks = sum(
            np.asarray(m.predict(x), dtype=int).reshape(-1) for m in self.models
        )
        return self.classes[ranks].tolist()
