"""Train-only topic histories and tabular stance twins. See docs/tabular.md."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ("last", "mean", "slope", "count", "recency", "hedge_share")
HYBRID = ("quote_stance", "axis_1", "axis_2", "missing_quote")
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
    as_of: pd.Timestamp | None = None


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
    """Freeze history across each UTC date, including all episodes that share it."""
    _check_training(records)
    if records.empty or not records.stance.isin(range(-2, 3)).all():
        raise ValueError("expected nonempty training records with stances -2..2")
    if (
        records.topic.isna().any()
        or records.hedge.isna().any()
        or not pd.api.types.is_bool_dtype(records.hedge)
    ):
        raise ValueError("need topic and boolean hedge")
    dates = pd.to_datetime(records.date, errors="raise", utc=True).dt.normalize()
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("training dates must be chronological")
    if "episode_id" in records and (
        records.episode_id.isna().any()
        or dates.groupby(records.episode_id).nunique().gt(1).any()
    ):
        raise ValueError("each training episode needs one date")
    histories = {}
    rows = []
    for date, group in records.groupby(dates, sort=False):
        day = (date - dates.iloc[0]).days
        for topic, stance in zip(group.topic, group.stance, strict=True):
            rows.append((topic, stance, *_features(histories.get(topic), day)))
        for topic, stance, hedge in zip(
            group.topic, group.stance, group.hedge, strict=True
        ):
            histories.setdefault(topic, []).append((day, stance, hedge))
    final = [(topic, *_features(history, day)) for topic, history in histories.items()]
    return T2(
        pd.DataFrame(rows, columns=["topic", "stance", *FEATURES]),
        pd.DataFrame(final, columns=["topic", *FEATURES]),
        dates.iloc[-1],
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
        features = frame.loc[:, self.columns]
        x = features.to_numpy(dtype=float)
        if not np.isfinite(
            features.drop(columns="quote_stance", errors="ignore").to_numpy(dtype=float)
        ).all():
            raise ValueError("nonfinite T2 feature")
        if "quote_stance" in self.columns:
            missing = features.quote_stance.isna()
            if (
                not features.missing_quote.equals(missing)
                or not features.quote_stance[~missing].between(-2, 2).all()
            ):
                raise ValueError("invalid quote stance or missing_quote flag")
            if self.model != "tree":
                # Other backends may require finite input. Fit only on this prefix.
                if not self.ready:
                    from sklearn.impute import SimpleImputer

                    self.imputer = SimpleImputer(strategy="most_frequent").fit(x)
                x = self.imputer.transform(x)
        if self.model in ("corels", "gosdt"):
            if not self.ready:
                self.cuts = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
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
        self.as_of = table.as_of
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

    def _snapshot(self, questions):
        frame = self.final.reindex(questions.topic).reset_index(drop=True)
        if self.as_of is not None:
            elapsed = (
                pd.to_datetime(questions.date, utc=True).dt.normalize() - self.as_of
            ).dt.days
            if not elapsed.gt(0).all():
                raise ValueError("predictions must follow the training dates")
            frame["recency"] += elapsed.to_numpy()
        return frame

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
        frame = self._snapshot(questions)
        frame[list(FEATURES)] = frame[list(FEATURES)].fillna(0)
        if "quote_stance" in self.columns:
            frame[["axis_1", "axis_2"]] = frame[["axis_1", "axis_2"]].fillna(0)
            frame.loc[~topics.isin(self.final.index).to_numpy(), "quote_stance"] = (
                np.nan
            )
            frame["missing_quote"] = frame.quote_stance.isna()
        return self._predict_frame(frame)

    def _predict_frame(self, frame):
        if not self.models:
            return [self.majority] * len(frame)
        x = self._matrix(frame)
        # Binary estimators vote on each successive observed stance threshold.
        ranks = sum(
            np.asarray(m.predict(x), dtype=int).reshape(-1) for m in self.models
        )
        return self.classes[ranks].tolist()


def tabpfn_checkpoint() -> Path:
    """Cache the verified public v2 classifier, or use the caller's local file."""
    import hashlib
    import os
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    if override := os.getenv("DP_TABPFN_CHECKPOINT"):
        return Path(override)
    file = Path("runs/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt")
    checksum = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        url = (
            f"https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/{file.name}"
        )
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("unexpected TabPFN checkpoint")
        with NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
        raise ValueError("unexpected cached TabPFN checkpoint")
    return file


class HybridTwin(TabularTwin):
    """M5 with prior T1 quote stances and latest prior daily T3 axis means."""

    def __init__(self, t3, model="tree", *, checkpoint=None):
        super().__init__(model, hybrid=True, checkpoint=checkpoint)
        columns = ["source_id", "episode_id", "date", "axis", "position"]
        if "split" in t3:
            columns.append("split")
        self.t3 = t3[columns].copy()

    def fit(self, records: pd.DataFrame) -> None:
        self.ready = False
        self.quote_abstentions = []
        _check_training(self.t3)
        records = records.reset_index(drop=True)
        table = build_t2(records)
        keys = ["source_id", "episode_id", "date"]
        placements = self.t3.merge(records[keys], on=keys, validate="many_to_one")
        if (
            len(placements) != 2 * len(records)
            or placements.duplicated(["source_id", "axis"]).any()
            or not placements.axis.isin([1, 2]).all()
            or not placements.position.between(-2, 2).all()
        ):
            raise ValueError("expected two T3 axes per training source")
        daily = placements.groupby(["date", "axis"]).position.mean().unstack()
        examples = table.examples
        examples[["axis_1", "axis_2"]] = 0.0
        examples["quote_stance"] = np.nan
        history = {}
        medians = {}
        previous = None
        for day, group in records.groupby("date", sort=False):
            if previous is not None:
                examples.loc[group.index, ["axis_1", "axis_2"]] = daily.loc[
                    previous
                ].values
            examples.loc[group.index, "quote_stance"] = group.topic.map(medians)
            # Add labels only after every example on this date has its features.
            for topic, rows in group.groupby("topic", sort=False, observed=True):
                history[topic] = (history.get(topic, []) + rows.stance.tolist())[-5:]
                medians[topic] = float(np.median(history[topic]))
            previous = day
        self.last_day = pd.Timestamp(previous)
        examples["missing_quote"] = examples.quote_stance.isna()
        self._log_missing(records.loc[examples.missing_quote], "fit")
        table.snapshots["quote_stance"] = table.snapshots.topic.map(medians)
        table.snapshots["missing_quote"] = False
        for axis in (1, 2):
            table.snapshots[f"axis_{axis}"] = daily.at[previous, axis]
        super().fit(table)

    def _log_missing(self, rows, stage):
        counts = rows.groupby(["topic", "date"], sort=False, observed=True).size()
        for (topic, date), n in counts.items():
            self.quote_abstentions.append(
                {
                    "stage": stage,
                    "topic": topic,
                    "date": date,
                    "reason": "No prior topic evidence",
                    "missing_inputs": int(n),
                }
            )

    def predict(self, questions):
        if not self.ready:
            raise RuntimeError("fit first")
        if questions.empty:
            return []
        inputs = questions[["topic", "date"]].reset_index(drop=True)
        if not (pd.to_datetime(inputs.date) > self.last_day).all():
            raise ValueError("predictions must follow the training dates")
        frame = self._snapshot(inputs)
        missing = frame.quote_stance.isna()
        self._log_missing(inputs.loc[missing], "predict")
        frame.loc[missing, list(FEATURES)] = 0
        frame["missing_quote"] = missing
        frame[["axis_1", "axis_2"]] = self.final.iloc[0][["axis_1", "axis_2"]].values
        return self._predict_frame(frame)
