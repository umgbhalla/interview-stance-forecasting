"""C11 retrieval audit. No forecast fitting or use of the validation answer."""

import json

import numpy as np
import pandas as pd

from .cv import folds


def _probability(rates, ids):
    return (0.5 + rates.loc[ids].sum()) / (1.5 + len(ids))


def audit_links(rows, links, predictions):
    """Verify B3 citations and remove each cited question, backfilling rank six."""
    if rows.source_id.isna().any() or not rows.source_id.is_unique:
        raise ValueError("Expected distinct source records")
    target = predictions.loc[
        predictions.model == "content", ["question_id", "fold", "p_neg"]
    ].drop_duplicates()
    forecasts = target.set_index("question_id", verify_integrity=True)
    if links.duplicated(["question_id", "rank"]).any() or set(forecasts.index) != set(
        links.question_id
    ):
        raise ValueError("Unpaired B3 forecasts and citations")
    checked = []
    for fold, (fit, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        bank = fit.drop_duplicates("question_id").sort_values("question_id")
        vectors = np.stack(bank.q_embedding).astype(float)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        earlier = fit.groupby("question_id")
        rates = earlier.sign.apply(lambda values: values.lt(0).mean())
        sources = earlier.source_id.agg(list)
        for q in (
            valid[["question_id", "date", "episode_id", "q_embedding"]]
            .drop_duplicates("question_id")
            .itertuples()
        ):
            refs = links.loc[links.question_id == q.question_id].sort_values("rank")
            v = np.asarray(q.q_embedding, dtype=float)
            similarity = vectors @ (v / np.linalg.norm(v))
            indices = np.argsort(-similarity, kind="stable")[:6]
            top = bank.iloc[indices]
            expected = top.head(5)
            if (
                refs.neighbor.tolist() != expected.question_id.tolist()
                or refs["rank"].tolist() != list(range(1, len(expected) + 1))
                or not np.allclose(refs.cosine, similarity[indices[:5]])
                or refs.neighbor_date.tolist() != expected.date.tolist()
                or refs.neighbor_episode.tolist() != expected.episode_id.tolist()
                or not refs.date.eq(q.date).all()
                or not refs.episode_id.eq(q.episode_id).all()
                or not refs.fit_end.eq(fit.date.max()).all()
                or not refs.neighbor_date.lt(q.date).all()
                or refs.neighbor_episode.eq(q.episode_id).any()
                or not refs.fold.eq(fold).all()
                or forecasts.at[q.question_id, "fold"] != fold
                or not np.allclose(refs.negative_fraction, rates.loc[refs.neighbor])
            ):
                raise ValueError("Invalid or out-of-window B3 citation")

            p = _probability(rates, expected.question_id)
            if not np.isclose(p, forecasts.at[q.question_id, "p_neg"]):
                raise ValueError("Citations do not reproduce B3 probability")
            for ref in refs.itertuples():
                kept = top.question_id[top.question_id != ref.neighbor]
                without = _probability(rates, kept)
                checked.append(
                    {
                        "question_id": q.question_id,
                        "fold": fold,
                        "neighbor": ref.neighbor,
                        "source_ids": json.dumps(sources[ref.neighbor]),
                        "distinct_neighbor_episodes": expected.episode_id.nunique(),
                        "newest_support": expected.date.max(),
                        "p_neg": p,
                        "without_neighbor": without,
                        "changed": not np.isclose(p, without),
                    }
                )
    if len(checked) != len(links):
        raise ValueError("Unexpected citation outside validation windows")
    return pd.DataFrame(checked)
