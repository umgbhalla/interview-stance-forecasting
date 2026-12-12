"""Expanding windows over frozen train dates. Never split an episode or date."""

import itertools

import numpy as np


def folds(t1, dates, *, splits=3, min_train_dates=2):
    """Partition intact date groups to minimize squared block-size deviations.

    Balance distinct questions when available. Episode IDs cannot span dates.
    The initial block is warmup. All subsequent blocks are validation windows.
    """
    if (
        splits < 1
        or min_train_dates < 1
        or not t1.date.isin(set(dates)).all()
        or t1.date.isna().any()
        or not t1.date.is_monotonic_increasing
    ):
        raise ValueError("Need chronological records on training dates")
    if "episode_id" in t1 and (
        t1.episode_id.isna().any()
        or t1.groupby("episode_id").date.nunique().gt(1).any()
    ):
        raise ValueError("each episode must have one date")
    groups = t1.groupby("date", sort=False)
    sizes = groups.question_id.nunique() if "question_id" in t1 else groups.size()
    if len(sizes) < min_train_dates + splits:
        raise ValueError("too few distinct dates for expanding folds")
    # Dynamic program over boundaries. Minimize sum of block size squared,
    # equivalent to minimizing deviations from the common target size.
    cumulative = np.r_[0, sizes.cumsum().to_numpy()]
    best = {
        i: (int(cumulative[i]) ** 2, ())
        for i in range(min_train_dates, len(sizes) - splits + 1)
    }
    for k in range(1, splits + 1):
        best = {
            end: min(
                (cost + int(cumulative[end] - cumulative[start]) ** 2, (*path, start))
                for start, (cost, path) in best.items()
                if start < end
            )
            for end in range(min_train_dates + k, len(sizes) - splits + k + 1)
        }
    boundaries = best[len(sizes)][1] + (len(sizes),)
    rows = np.r_[0, groups.size().cumsum().to_numpy()]
    for start, end in itertools.pairwise(boundaries):
        yield (
            t1.iloc[: rows[start]].reset_index(drop=True),
            t1.iloc[rows[start] : rows[end]].reset_index(drop=True),
        )


def predict_fold(fit, valid, t3, t4, feature_log, fold):
    import pandas as pd

    from .content import ContentTwin
    from .drift import DriftTwin
    from .negativity import HierarchicalNegativity
    from .tabular import MODELS, TabularTwin, build_t2, tabpfn_checkpoint

    # No quote, answer rewrite or label from a validation record reaches a twin.
    inputs = valid[["topic", "date"]].copy()
    train4 = fit.merge(
        t4[["source_id", "question"]], on="source_id", how="left", validate="one_to_one"
    )
    drift = DriftTwin()
    drift.fit(fit)
    drift_inputs = valid[
        [
            col
            for col in (
                "episode_id",
                "date",
                "domain",
                "format",
                "q_domain",
                "q_format",
            )
            if col in valid
        ]
    ]
    probabilities = drift.predict_stance_proba(drift_inputs)
    # Only explicitly named, pre-answer question tags can enter the challenger.
    features = [
        c
        for c in (
            "q_controversy",
            "q_length",
            "q_framing",
            "q_target_type",
            "q_relationship",
        )
        if c in fit and c in valid
    ]
    challenger = HierarchicalNegativity(features)
    challenger.fit(fit)
    challenger_inputs = valid[[*drift_inputs.columns, *features]]
    content = ContentTwin()
    content.fit(train4)
    links = content.link(inputs)
    predictions = {
        "content": links.prediction.tolist(),
        "drift": (probabilities.argmax(axis=1) - 2).tolist(),
    }
    table = build_t2(fit)
    for name in MODELS:
        twin = TabularTwin(
            name, checkpoint=tabpfn_checkpoint() if name == "tabpfn" else None
        )
        twin.fit(table)
        predictions[name] = twin.predict(inputs)
    details = pd.DataFrame(
        {
            "question_id": valid.source_id,
            "episode_id": valid.episode_id,
            "date": valid.date,
            "topic": valid.topic,
            "gold_stance": valid.stance,
            "covered": valid.topic.isin(fit.topic),
            "hierarchical_p_neg": challenger.predict_neg(challenger_inputs),
            "drift_p_neg": probabilities[:, :2].sum(axis=1),
            "drift_p_neutral": probabilities[:, 2],
            "drift_p_pos": probabilities[:, 3:].sum(axis=1),
            "nearest_source_id": links.nearest_source_id,
            "cosine": links.cosine,
            "threshold": content.threshold,
        }
    )
    details["content_abstention_reason"] = [
        "below fitted cosine cutoff" if v is None else None
        for v in predictions["content"]
    ]
    details["last-stance_abstention_reason"] = [
        "no prior topic record" if v is None else None
        for v in predictions["last-stance"]
    ]
    return details, predictions


def evaluate(manifest, split, t1, t3, t4, feature_log=None):
    import pandas as pd

    train = set(split["train"])
    if train.intersection(split["held_out"]):
        raise ValueError("Overlapping split")
    dates = {r["id"]: r["date"] for r in manifest if r["id"] in train}
    if set(dates) != train or any(
        not frame.episode_id.map(dates).eq(frame.date).all() for frame in (t1, t3, t4)
    ):
        raise ValueError("Outside frozen training episodes")
    if feature_log is None:
        feature_log = []
    parts = []
    answers = {}
    for i, (fit, valid) in enumerate(folds(t1, dates.values()), 1):
        print(f"CV {i}: {len(fit)} prior, {len(valid)} validation", flush=True)
        questions, predictions = predict_fold(fit, valid, t3, t4, feature_log, i)
        parts.append(questions.assign(fold=i, fit_end=fit.date.max(), fit_n=len(fit)))
        for name, values in predictions.items():
            answers.setdefault(name, []).extend(values)
    q = pd.concat(parts, ignore_index=True)
    return q, answers
