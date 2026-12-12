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


def axis_map(t1, t3):
    """Repeat T3's absolute signal rule inside each training window."""
    import pandas as pd

    signals = t3.merge(
        t1[["source_id", "topic"]], on="source_id", validate="many_to_one"
    )
    weights = (
        signals.position.abs().groupby([signals.topic, signals.axis]).sum().unstack()
    )
    axes = weights.loc[weights[1] != weights[2]].idxmax(axis=1)
    return pd.DataFrame({"topic": axes.index, "axis": axes.values})


def predict_fold(fit, valid, t3, t4, cfg, feature_log, fold):
    import pandas as pd

    from .content import ContentTwin
    from .dynamic import DynamicTwin
    from .llm_twin import LLMTwin
    from .tabular import MODELS, HybridTwin, TabularTwin, build_t2, tabpfn_checkpoint

    # No quote, answer rewrite or label from a validation record reaches a twin.
    inputs = valid[["topic", "date"]].copy()
    train3 = t3[t3.source_id.isin(fit.source_id)]
    train4 = fit.merge(
        t4[["source_id", "question"]], on="source_id", how="left", validate="one_to_one"
    )
    dynamic = DynamicTwin(axis_map(fit, train3))
    dynamic.fit(train3, stances=fit)
    content = ContentTwin()
    content.fit(train4)
    links = content.link(inputs)
    predictions = {
        "content": links.prediction.tolist(),
        "dynamic": dynamic.predict(inputs),
    }
    table = build_t2(fit)
    for name in MODELS:
        twin = TabularTwin(
            name, checkpoint=tabpfn_checkpoint() if name == "tabpfn" else None
        )
        twin.fit(table)
        predictions[name] = twin.predict(inputs)
    diagnostics = {}
    for twin in [
        LLMTwin(k=0, cfg=cfg),
        LLMTwin(k=5, cfg=cfg),
        HybridTwin(LLMTwin(k=5, cfg=cfg), train3),
    ]:
        twin.fit(fit)
        predictions[twin.name] = twin.predict(inputs)
        if isinstance(twin, LLMTwin):
            for column in ("prompt_hash", "quote_count", "abstention_reason"):
                diagnostics[f"{twin.name}_{column}"] = [
                    row[column] for row in twin.diagnostics
                ]
        else:
            feature_log.extend(
                {**event, "fold": fold} for event in twin.quote_abstentions
            )
    details = pd.DataFrame(
        {
            **diagnostics,
            "question_id": valid.source_id,
            "episode_id": valid.episode_id,
            "date": valid.date,
            "topic": valid.topic,
            "gold_stance": valid.stance,
            "covered": valid.topic.isin(fit.topic),
            "nearest_source_id": links.nearest_source_id,
            "cosine": links.cosine,
            "threshold": content.threshold,
        }
    )
    details["content_abstention_reason"] = [
        "below fitted cosine cutoff" if v is None else None
        for v in predictions["content"]
    ]
    for name in ("last-stance", "dynamic"):
        details[name + "_abstention_reason"] = [
            "no prior topic record" if v is None else None for v in predictions[name]
        ]
    return details, predictions


def evaluate(manifest, split, t1, t3, t4, probe, cfg, feature_log=None):
    import pandas as pd

    from .transform.model import BULK, CHECK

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
        questions, predictions = predict_fold(fit, valid, t3, t4, cfg, feature_log, i)
        parts.append(questions.assign(fold=i, fit_end=fit.date.max(), fit_n=len(fit)))
        for name, values in predictions.items():
            answers.setdefault(name, []).extend(values)
    q = pd.concat(parts, ignore_index=True)
    guesses = probe.pivot(index="topic", columns="model", values="guess").loc[
        q.topic, [BULK, CHECK]
    ]
    if not guesses.isin(range(-2, 3)).all().all():
        raise ValueError("Missing probe")
    q["haiku_hit"], q["sonnet_hit"] = (
        guesses.to_numpy() == q.gold_stance.to_numpy()[:, None]
    ).T
    q["leaked"] = q.haiku_hit | q.sonnet_hit
    return q, answers
