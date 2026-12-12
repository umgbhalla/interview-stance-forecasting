"""TRAIN-only claim identity, interval consolidation and independent rating decisions."""

import json
from hashlib import sha256


def claim_id(target, dimension, scale, polarity):
    if polarity not in (-1, 1) or not all(
        x.strip() for x in (target, dimension, scale)
    ):
        raise ValueError("Incomplete claim")
    key = [" ".join(x.casefold().split()) for x in (target, dimension, scale)]
    return sha256(json.dumps([*key, polarity]).encode()).hexdigest()


def merge_spans(rows, train):
    """Use half-open offsets. Merge transitive overlaps within one turn and claim."""
    groups = {}
    for r in rows:
        ep, t, _ = r["source_id"].split(":")
        if (
            ep != r["episode_id"]
            or ep not in train
            or not 0 <= r["span_start"] < r["span_end"]
        ):
            raise ValueError("Invalid TRAIN span")
        groups.setdefault((ep, t, r["claim_id"]), []).append(r)
    out = []
    for key in sorted(groups):
        current = None
        for r in sorted(
            groups[key], key=lambda r: (r["span_start"], r["span_end"], r["source_id"])
        ):
            if current is None or current["span_end"] <= r["span_start"]:
                current = {
                    k: r[k]
                    for k in (
                        "episode_id",
                        "source_id",
                        "claim_id",
                        "span_start",
                        "span_end",
                    )
                }
                current["members"] = []
                out.append(current)
            current["span_end"] = max(current["span_end"], r["span_end"])
            current["members"].append(r["source_id"])
    return out


def resolve(left, right, adjudicate):
    """Only invoke a third transformation on disputes. Keep original votes for alpha."""
    if left["model"] == right["model"] or left["source_id"] != right["source_id"]:
        raise ValueError("Need two independent raters on the same source")

    def vote(r):
        return r["claim_id"], r["topic_code"], r["sign"]

    def uncertain(r):
        return (
            r["confidence"] != "high"
            or r.get("review")
            or r["topic_code"].startswith(("X", "N", "S06"))
            or r["sign"] not in (-1, 0, 1)
        )

    if uncertain(left) or uncertain(right):
        return None
    if vote(left) == vote(right):
        return left
    third = adjudicate(left["source_id"])
    if third["source_id"] != left["source_id"] or third["model"] in {
        left["model"],
        right["model"],
    }:
        raise ValueError("Invalid adjudication")
    if uncertain(third) or vote(third) not in (vote(left), vote(right)):
        return None
    return third
