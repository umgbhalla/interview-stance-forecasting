"""C4/C11 long-form alignment after source review. No automatic target inference."""

import pandas as pd

from .claims import claim_id
from .label_report import KEYS, alpha

UNIT = [*KEYS, "stance_n"]
CLAIM = [*KEYS, "claim_id"]
RATING = [*CLAIM, "topic_code", "sign"]


def project_gold(grades, crosswalk, passages, parents):
    """Resolve reviewed (passage, stance) tuples and preserve unresolved rows.

    passages is the approved evaluation slice, indexed by source_id with episode_id
    as values. crosswalk contains only reviewed matches to the canonical bank.
    """
    fields = [*UNIT, "ref_topic_leaf", "ref_topic_parent", "on_question_target", "sign"]
    gold = grades[fields].copy()
    if (
        passages.empty
        or not passages.index.is_unique
        or passages.isna().any()
        or set(gold.source_id) != set(passages.index)
        or not gold.source_id.map(passages).eq(gold.episode_id).all()
        or gold.duplicated(UNIT).any()
    ):
        raise ValueError("Invalid passage or stance identity")
    present = gold.stance_n.notna()
    active = gold.loc[present]
    if (
        gold.loc[~present, "source_id"].isin(active.source_id).any()
        or gold.loc[~present, "sign"].notna().any()
        or not active.stance_n.ge(1).all()
        or not active.stance_n.mod(1).eq(0).all()
        or not active.sign.isin([-1, 0, 1]).all()
        or not active.ref_topic_leaf.isin(parents).all()
        or not active.ref_topic_leaf.map(parents).eq(active.ref_topic_parent).all()
        or not active.on_question_target.isin(["yes", "no", True, False]).all()
    ):
        raise ValueError("Invalid gold stance, topic or null passage")
    if "reference_only" in crosswalk and crosswalk.reference_only.any():
        raise ValueError("Reference-only rows are not a reviewed crosswalk")
    if not set(UNIT).issubset(crosswalk):
        raise ValueError("Need explicit stance numbers in the reviewed crosswalk")
    links = crosswalk[[*UNIT, "target", "dimension", "scale", "polarity"]].copy()
    if (
        links.isna().any().any()
        or links.duplicated(UNIT).any()
        or not pd.MultiIndex.from_frame(links[UNIT])
        .isin(pd.MultiIndex.from_frame(active[UNIT]))
        .all()
    ):
        raise ValueError("Invalid reviewed linkage")
    links["claim_id"] = [
        claim_id(r.target, r.dimension, r.scale, r.polarity) for r in links.itertuples()
    ]
    links["claim_id"] = links.claim_id.astype("string")
    if (
        "claim_id" in crosswalk
        and not links.claim_id.eq(crosswalk.claim_id).fillna(False).all()
    ):
        raise ValueError("Canonical claim hash mismatch")
    if links.duplicated(CLAIM).any():
        raise ValueError("Multiple gold stances map to one passage claim")
    aligned = gold.merge(
        links[UNIT + ["claim_id"]], how="left", on=UNIT, validate="one_to_one"
    )
    return aligned.rename(columns={"ref_topic_leaf": "topic_code"})


def compare(gold, accepted, queue, *, parents, raters=None):
    """Keep every reference unit. Count unmatched outputs separately."""
    if gold.loc[gold.claim_id.notna()].duplicated(CLAIM).any():
        raise ValueError("Duplicate canonical claim in gold")
    episodes = (
        gold.drop_duplicates(KEYS)
        .set_index("source_id", verify_integrity=True)
        .episode_id
    )

    def checked(frame, fields):
        result = frame[fields].astype({"claim_id": "string"})
        if (
            result.isna().any().any()
            or result.duplicated(CLAIM).any()
            or not result.source_id.map(episodes).eq(result.episode_id).all()
            or not result.claim_id.str.fullmatch("[0-9a-f]{64}").all()
        ):
            raise ValueError("Invalid projected claim or episode")
        if "sign" in fields and (
            not result.sign.isin([-1, 0, 1]).all()
            or not result.topic_code.isin(parents).all()
        ):
            raise ValueError("Invalid projected rating")
        return result

    predictions = checked(accepted, RATING)
    pending = checked(queue, CLAIM)
    if not predictions.merge(pending, on=CLAIM).empty:
        raise ValueError("Queued claim also in accepted labels")
    joined = gold.merge(
        predictions.rename(columns={"topic_code": "pred_topic", "sign": "pred_sign"}),
        on=CLAIM,
        how="left",
        validate="many_to_one",
    )
    joined = joined.merge(
        pending.assign(queued=True), on=CLAIM, how="left", validate="many_to_one"
    )
    joined["queued"] = joined.queued.eq(True)
    has = joined.stance_n.notna()
    matched = joined.pred_sign.notna()
    stats = {
        "passages": len(episodes),
        "rows": len(joined),
        "no_stance": int((~has).sum()),
        "stances": int(has.sum()),
        "unresolved": int((has & joined.claim_id.isna()).sum()),
        "review_queue": len(pending),
        "queued_gold": int(joined.queued.sum()),
        "matched": int(matched.sum()),
        "missed": int((has & ~matched).sum()),
        "unmatched_outputs": len(predictions) - int(matched.sum()),
        "sign_correct": int((matched & joined.sign.eq(joined.pred_sign)).sum()),
        "parent_correct": int(
            (matched & joined.ref_topic_parent.eq(joined.pred_topic.map(parents))).sum()
        ),
        "leaf_correct": int((matched & joined.topic_code.eq(joined.pred_topic)).sum()),
    }
    for key in ("sign", "parent", "leaf"):
        stats[key + "_recovery"] = (
            stats[key + "_correct"] / stats["stances"] if stats["stances"] else None
        )
    if raters is not None:
        left, right = raters
        pairs = checked(left, RATING).merge(
            checked(right, RATING), on=CLAIM, validate="one_to_one"
        )
        stats["paired"] = len(pairs)
        for sign in (-1, 0, 1):
            stats[f"sign_{sign}_alpha"] = alpha(
                zip(pairs.sign_x.eq(sign), pairs.sign_y.eq(sign), strict=True)
            )
        for field in ("sign", "topic_code"):
            stats[field + "_alpha"] = alpha(
                zip(pairs[field + "_x"], pairs[field + "_y"], strict=True)
            )
    return joined, stats
