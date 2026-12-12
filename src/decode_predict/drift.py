"""C8 drift baseline and prior-only negativity feature for C9."""

import numpy as np
import pandas as pd


def _tags(frame, column):
    if column not in frame and f"q_{column}" in frame:
        column = f"q_{column}"
    if column not in frame:
        return np.full(len(frame), "", dtype=object)
    return (
        frame[column]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.casefold()
        .replace("unknown", "")
        .to_numpy(dtype=object)
    )


def _days(frame):
    days = pd.to_datetime(frame.date, errors="raise", utc=True)
    if days.isna().any():
        raise ValueError("missing date")
    return days.to_numpy(dtype="datetime64[D]").astype(int)


class DriftTwin:
    """Pool sparse domain and format cells toward earlier episode rates."""

    name = "drift"

    def __init__(self, half_life_days=5 * 365.25, strength=3.0):
        if not all(np.isfinite(v) and v > 0 for v in (half_life_days, strength)):
            raise ValueError("expected positive finite half-life and strength")
        self.half_life_days = half_life_days
        self.strength = strength
        self.ready = False

    def fit(self, records: pd.DataFrame) -> None:
        self.ready = False
        if (
            records.empty
            or records.episode_id.isna().any()
            or not records.stance.isin(range(-2, 3)).all()
            or ("split" in records and not records.split.isin(["train"]).all())
        ):
            raise ValueError("expected training episodes with stances -2..2")
        self.days = _days(records)
        episodes = records.episode_id
        if pd.Series(self.days).groupby(episodes.to_numpy()).nunique().gt(1).any():
            raise ValueError("each episode must have a single date")
        self.ids = episodes.to_numpy(copy=True)
        if "question_id" in records:
            questions = records.question_id
            if (
                questions.isna().any()
                or episodes.groupby(questions).nunique().gt(1).any()
            ):
                raise ValueError("each question must belong to one episode")
            # Split the episode equally among questions, then among their labels.
            n_questions = questions.groupby(episodes).transform("nunique")
            n_labels = questions.map(questions.value_counts())
            self.mass = 1.0 / (n_questions * n_labels).to_numpy(dtype=float)
        else:
            self.mass = 1.0 / episodes.map(episodes.value_counts()).to_numpy(
                dtype=float
            )
        self.domain = _tags(records, "domain")
        self.format = _tags(records, "format")
        self.labels = np.eye(5)[records.stance.to_numpy(dtype=int) + 2]
        self.ready = True

    def _forecast(self, day, episode, domain, medium):
        eligible = (self.days < day) & (self.ids != episode)
        weights = np.zeros(len(self.days))
        weights[eligible] = self.mass[eligible] * np.exp2(
            (self.days[eligible] - day) / self.half_life_days
        )
        # Jeffreys smoothing for three signs, split each nonzero sign
        # evenly across the two possible magnitudes.
        counts = weights @ self.labels + [0.25, 0.25, 0.5, 0.25, 0.25]
        pooled = counts / counts.sum()
        masks = []
        for tag, values in ((domain, self.domain), (medium, self.format)):
            if tag and np.any(eligible & (values == tag)):
                masks.append(values == tag)
        if not masks:
            return pooled

        def shrink(mask, prior):
            counts = weights[mask] @ self.labels[mask] + self.strength * prior
            return counts / counts.sum()

        margins = [shrink(mask, pooled) for mask in masks]
        if len(masks) == 1:
            return margins[0]
        return shrink(masks[0] & masks[1], np.mean(margins, axis=0))

    def predict_stance_proba(self, questions: pd.DataFrame) -> np.ndarray:
        """Probabilities for -2, -1, 0, +1, +2 in input order."""
        if not self.ready:
            raise RuntimeError("fit first")
        ids = (
            questions.episode_id
            if "episode_id" in questions
            else [None] * len(questions)
        )
        if pd.isna(ids).any() and "episode_id" in questions:
            raise ValueError("missing question episode")
        keys = list(
            zip(
                _days(questions),
                ids,
                _tags(questions, "domain"),
                _tags(questions, "format"),
                strict=True,
            )
        )
        rates = {key: self._forecast(*key) for key in dict.fromkeys(keys)}
        return np.array([rates[key] for key in keys], dtype=float).reshape(-1, 5)

    def predict_proba(self, questions: pd.DataFrame) -> np.ndarray:
        """Probabilities for negative, neutral and positive."""
        p = self.predict_stance_proba(questions)
        return np.column_stack((p[:, :2].sum(axis=1), p[:, 2], p[:, 3:].sum(axis=1)))

    def predict_neg(self, questions: pd.DataFrame) -> np.ndarray:
        """Use on the fit frame itself for leakage-safe training features."""
        return self.predict_proba(questions)[:, 0]

    def predict(self, questions: pd.DataFrame) -> list[int]:
        return (self.predict_proba(questions).argmax(axis=1) - 1).tolist()
