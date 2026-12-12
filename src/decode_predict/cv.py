"""Expanding windows over frozen train dates. Never split an episode or date."""

import numpy as np


def folds(t1, dates):
    days = sorted(set(dates))
    if (
        len(days) < 4
        or not t1.date.isin(days).all()
        or not t1.date.is_monotonic_increasing
    ):
        raise ValueError("Need chronological records on at least four train dates")
    for block in np.array_split(days, 4)[1:]:
        fit = t1.loc[t1.date < block[0]]
        valid = t1.loc[t1.date.isin(block)]
        if valid.empty:
            continue
        if fit.date.nunique() < 2:
            raise ValueError("Content tuning needs two prior dates")
        yield fit.reset_index(drop=True), valid.reset_index(drop=True)


def predict_fold(fit, valid, t3, t4, feature_log, fold):
    import pandas as pd

    from .content import ContentTwin
    from .drift import DriftTwin
    from .negativity import HierarchicalNegativity
    from .tabular import MODELS, HybridTwin, TabularTwin, build_t2, tabpfn_checkpoint

    # No quote, answer rewrite or label from a validation record reaches a twin.
    inputs = valid[["topic", "date"]].copy()
    train3 = t3[t3.source_id.isin(fit.source_id)]
    train4 = fit.merge(
        t4[["source_id", "question"]], on="source_id", how="left", validate="one_to_one"
    )
    drift = DriftTwin()
    drift.fit(fit)
    drift_inputs = valid[
        [col for col in ("episode_id", "date", "domain", "format") if col in valid]
    ]
    probabilities = drift.predict_stance_proba(drift_inputs)
    # Only explicitly named, pre-answer question tags can enter the challenger.
    features = [
        c
        for c in ("q_controversy", "q_length", "q_framing")
        if c in fit and c in valid and pd.api.types.is_numeric_dtype(fit[c])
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
    hybrid = HybridTwin(train3)
    hybrid.fit(fit)
    predictions[hybrid.name] = hybrid.predict(inputs)
    feature_log.extend({**event, "fold": fold} for event in hybrid.quote_abstentions)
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
