"""Exact question retrieval with strictly earlier training neighbors."""

import numpy as np
import pandas as pd

from .score import metrics
from .transform.tables import embed, links


def unit_vectors(encoder, texts):
    if not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("Expected nonempty questions")
    x = np.asarray(encoder(texts), dtype=float)
    if x.ndim != 2 or len(x) != len(texts) or not np.isfinite(x).all():
        raise ValueError("Invalid question embeddings")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Zero embedding")
    return x / norm


class ContentTwin:
    name = "content"

    def __init__(self, encoder=embed):
        self.encoder = encoder
        self.threshold = None

    def fit(self, records: pd.DataFrame) -> None:
        self.threshold = None
        dates = pd.to_datetime(records.date, errors="raise")
        if (
            records.empty
            or not dates.is_monotonic_increasing
            or dates.isna().any()
            or ("split" in records and not records.split.isin(["train"]).all())
            or records.source_id.isna().any()
            or not records.source_id.is_unique
            or not records.stance.isin(range(-2, 3)).all()
        ):
            raise ValueError("Expected unique chronological training answers")
        self.ids = records.source_id.tolist()
        self.answers = dict(zip(self.ids, records.stance.astype(int), strict=True))
        self.vectors = unit_vectors(self.encoder, records.question.tolist())
        # Ignore supplied links. Rebuild each one with the same encoder as prediction.
        rows = records.assign(date=dates).to_dict("records")
        self.history = pd.DataFrame(links(rows, self.vectors)).dropna(
            subset=["nearest_source_id"]
        )
        if self.history.empty:
            raise ValueError("Threshold tuning requires two training dates")
        h = self.history
        h["correct"] = h.source_id.map(self.answers) == h.nearest_source_id.map(
            self.answers
        )
        # Optimize the same macro-F1 as M6, then accuracy, then selectivity.
        gold = h.source_id.map(self.answers).to_numpy()
        predicted = h.nearest_source_id.map(self.answers).to_numpy()
        scores = h.cosine.clip(-1, 1).round(7).to_numpy()

        def quality(cut):
            gated = np.where(scores >= cut, predicted, 3)
            accuracy, f1 = metrics(gold[None, :], gated[None, :])[0]
            return f1, accuracy, cut

        self.threshold = float(max(np.unique(scores), key=quality))

    def link(self, questions: pd.DataFrame) -> pd.DataFrame:
        if self.threshold is None:
            raise RuntimeError("fit first")
        texts = (
            questions.question.tolist()
            if "question" in questions
            else [f"What about {t}?" for t in questions.topic]
        )
        result = []
        if texts:
            vectors = unit_vectors(self.encoder, texts)
            for vector in vectors:
                scores = self.vectors @ vector
                i = int(scores.argmax())
                source = self.ids[i]
                score = float(scores[i].clip(-1, 1))
                result.append(
                    (
                        source,
                        score,
                        self.answers[source]
                        if np.round(score, 7) >= self.threshold
                        else None,
                    )
                )
        return pd.DataFrame(
            result,
            index=questions.index,
            columns=["nearest_source_id", "cosine", "prediction"],
            dtype=object,
        )

    def predict(self, questions: pd.DataFrame) -> list[int | None]:
        return self.link(questions).prediction.tolist()
