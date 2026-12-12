"""TRAIN support and sign agreement, independent of any forecasting model."""

import re

import pandas as pd


def confidence(records, episodes, years, matches, audited):
    if (
        records >= 8
        and episodes >= 4
        and years >= 2
        and audited > 0
        and 5 * matches >= 4 * audited
    ):
        return "confident"
    return "thin" if records >= 3 or episodes >= 2 else "unusable"


def _metrics(group):
    n = len(group)
    episodes = group.episode_id.nunique()
    years = group.date.str[:4].nunique()
    result = {
        "records": n,
        "episodes": episodes,
        "years": years,
        "repeat_episodes": max(0, episodes - 1),
        "negative": int(group.sign.eq(-1).sum()),
        "neutral": int(group.sign.eq(0).sum()),
        "positive": int(group.sign.eq(1).sum()),
    }
    matches = audited = 0
    basis = "none"
    for name in ["proxy", "gold100"]:
        valid = group[name].notna()
        count = int(valid.sum())
        hits = int((valid & group.sign.eq(group[name])).sum())
        result[name + "_n"] = count
        result[name + "_matches"] = hits
        result[name + "_agreement"] = hits / count if count else None
        if count:
            matches, audited, basis = hits, count, name
    result["basis"] = basis
    result["bin"] = confidence(n, episodes, years, matches, audited)
    return result


def gold_matches(records, grades):
    """Gold100 IDs mark turn starts. Match evidence without observing either sign."""

    def tokens(text):
        return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "

    valid = grades.loc[grades.gradable.eq("yes")].reset_index(drop=True)
    if not valid.sign.isin([-1, 0, 1]).all() or valid.evidence_span.isna().any():
        raise ValueError("invalid gold100 grade")
    keys = ["episode_id", "question_id", "turn", "ref_topic_leaf"]
    candidates = (
        records[records.retained]
        .assign(turn=records.source_id.str.rsplit(":", n=1).str[0])
        .merge(
            valid.assign(
                turn=valid.source_id.str.rsplit(":", n=1).str[0], grade=valid.index
            )[keys + ["grade", "evidence_span"]],
            on=keys,
        )
    )
    matches = candidates.loc[
        [
            bool(a.strip() and b.strip()) and (a in b or b in a)
            for a, b in zip(
                candidates.quote.map(tokens),
                candidates.evidence_span.map(tokens),
                strict=True,
            )
        ]
    ]
    unique = matches.loc[
        ~matches.source_id.duplicated(False) & ~matches.grade.duplicated(False)
    ]
    return unique[["source_id"]].assign(human_sign=unique.grade.map(valid.sign))


def _audit(records, audit):
    if audit is None:
        return pd.Series(float("nan"), index=records.index)
    if (
        not audit.source_id.is_unique
        or not audit.source_id.isin(records.source_id).all()
        or not audit.human_sign.dropna().isin([-1, 0, 1]).all()
    ):
        raise ValueError("invalid audit IDs or signs")
    return records.source_id.map(audit.set_index("source_id").human_sign)


def summarize(bank, records, hosts, proxy, *, gold=None, claims=None):
    """One row per bank code, including empty codes, then accepted item IDs."""
    parents = bank.set_index("id", verify_integrity=True).parent
    parents = parents.fillna(parents.index.to_series())
    for frame in (records, hosts):
        if (
            not frame.ref_topic_leaf.isin(parents.index).all()
            or not frame.ref_topic_leaf.map(parents).eq(frame.ref_topic_parent).all()
        ):
            raise ValueError("invalid bank hierarchy")
    if (
        not records.source_id.is_unique
        or not hosts.question_id.is_unique
        or not records.sign.isin([-1, 0, 1]).all()
        or (records.eligible_r6 & ~records.retained).any()
    ):
        raise ValueError("invalid input records")
    records = records.assign(
        proxy=_audit(records, proxy), gold100=_audit(records, gold)
    )
    rows = []

    def add(kind, code, label, group, questions):
        retained = group[group.retained]
        linked = group[group.eligible_r6]
        raw = _metrics(group)
        host_episodes = questions.episode_id.nunique()
        rows.append(
            {
                "kind": kind,
                "code": code,
                "label": label,
                **_metrics(retained),
                "host_questions": questions.question_id.nunique(),
                "host_episodes": host_episodes,
                "host_years": questions.date.str[:4].nunique(),
                "host_reasks": max(0, host_episodes - 1),
                **{"eligible_" + k: v for k, v in _metrics(linked).items()},
                **{
                    "inventory_" + k: v
                    for k, v in raw.items()
                    if k not in ("basis", "bin")
                },
            }
        )

    for topic in bank.itertuples():
        col = "ref_topic_parent" if pd.isna(topic.parent) else "ref_topic_leaf"
        add(
            "parent" if pd.isna(topic.parent) else "leaf",
            topic.id,
            topic.label,
            records[records[col] == topic.id],
            hosts[hosts[col] == topic.id],
        )
    if claims is not None:
        if (
            not claims.source_id.isin(records.source_id).all()
            or claims.duplicated(["source_id", "item_id"]).any()
            or claims.item_id.isna().any()
            or not claims.polarity.isin([-1, 1]).all()
        ):
            raise ValueError("invalid canonical item links")
        for item, links in claims.groupby("item_id"):
            group = records.merge(
                links[["source_id", "polarity"]], on="source_id", validate="one_to_one"
            )
            for col in ["sign", "proxy", "gold100"]:
                group[col] = group[col] * group.polarity
            add(
                "claim",
                item,
                "",
                group,
                hosts[hosts.question_id.isin(group.question_id)],
            )
    return pd.DataFrame(rows)
