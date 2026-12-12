"""Deterministic, pre-answer appearance context from sourced metadata."""

import pandas as pd

OCCASIONS = {
    "press_tour",
    "awards_campaign",
    "advocacy",
    "political_event",
    "crisis_response",
    "career_news",
    "retrospective",
    "sports_fan",
    "other_unknown",
}
MEDIA = {
    "junket",
    "late_night",
    "talk",
    "political_news",
    "entertainment_news",
    "print_qa",
    "podcast",
    "testimony",
}
INITIATORS = {"own_promotion", "outlet_initiated", "event_driven", "unknown"}
STYLES = {"friendly", "neutral", "adversarial"}


def build_context(metadata, coding, releases):
    """One row per approved primary appearance. Use dates only as metadata."""
    if not metadata.appearance_id.is_unique or set(metadata.appearance_id) != set(
        coding.appearance_id
    ):
        raise ValueError("expected exact appearance coverage")
    ctx = metadata[["appearance_id", "date"]].merge(
        coding, on="appearance_id", validate="one_to_one"
    )
    ctx = ctx.merge(releases, how="left", on="project_promoted", validate="many_to_one")
    for field, values in [
        ("occasion", OCCASIONS),
        ("medium", MEDIA),
        ("initiated_by", INITIATORS),
        ("host_stance_prior", STYLES),
    ]:
        if not ctx[field].isin(values).all():
            raise ValueError(f"invalid {field}")
    if (
        ctx.appearance_id.isna().any()
        or ctx.date.isna().any()
        or not ctx.occasion_secondary.dropna().isin(OCCASIONS).all()
        or ctx.occasion.eq(ctx.occasion_secondary).any()
        or not ctx.appearance_source.str.startswith("https://", na=False).all()
    ):
        raise ValueError("invalid appearance metadata")
    day = pd.to_datetime(ctx.date, format="%Y-%m-%d")
    release = pd.to_datetime(ctx.release_date, format="%Y-%m-%d")
    trigger = pd.to_datetime(ctx.trigger_date, format="%Y-%m-%d")
    ctx["days_to_release"] = (release - day).dt.days.astype("Int64")
    ctx["days_since_trigger"] = (day - trigger).dt.days.astype("Int64")
    promo = ctx.occasion.eq("press_tour") | ctx.occasion_secondary.eq("press_tour")
    if (
        not ctx.days_to_release[promo].between(-30, 60).fillna(False).all()
        or (
            ctx.project_promoted.notna()
            & (
                release.isna()
                | ~ctx.release_source.str.startswith("https://", na=False)
            )
        ).any()
    ):
        raise ValueError("missing or out-of-window release")
    event_types = {"career_news", "crisis_response"}
    events = ctx.occasion.isin(event_types) | ctx.occasion_secondary.isin(event_types)
    if (
        not ctx.trigger_source[events]
        .astype("string")
        .str.startswith("https://", na=False)
        .all()
        or ctx.trigger_event[events].isna().any()
        or trigger[events].isna().any()
        or ctx.days_since_trigger.lt(0).any()
        or ctx.days_since_trigger[
            ctx.occasion.eq("crisis_response")
            | ctx.occasion_secondary.eq("crisis_response")
        ]
        .gt(30)
        .any()
    ):
        raise ValueError("missing or out-of-window trigger")
    ctx["promotional"] = promo
    return ctx.sort_values(["date", "appearance_id"]).reset_index(drop=True)


def mix(context, questions, owners):
    mapping = owners.set_index("episode_id", verify_integrity=True).appearance_id
    if (
        not questions.question_id.is_unique
        or not questions.episode_id.map(mapping).isin(context.appearance_id).all()
    ):
        raise ValueError("unmapped or repeated question")
    counts = questions.episode_id.map(mapping).value_counts()
    q = context.appearance_id.map(counts).fillna(0).astype(int)
    return (
        context.assign(questions=q, represented=q.gt(0))
        .groupby("occasion")
        .agg(
            appearances=("appearance_id", "size"),
            with_questions=("represented", "sum"),
            questions=("questions", "sum"),
        )
        .reindex(sorted(OCCASIONS), fill_value=0)
    )
