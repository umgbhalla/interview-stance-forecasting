"""Passage-level binary presence, including passages with zero proposals."""

from itertools import combinations


def agreement(left, right):
    if (
        not left
        or left.keys() != right.keys()
        or any(type(x) is not bool for group in (left, right) for x in group.values())
    ):
        raise ValueError("Require explicit boolean decisions for identical passage IDs")
    n = len(left)
    yes = sum(left.values())
    other = sum(right.values())
    both = sum(left[k] and right[k] for k in left)
    neither = n - yes - other + both
    expected = yes * other + (n - yes) * (n - other)
    denominator = n * n - expected
    return {
        "n": n,
        "both": both,
        "left_only": yes - both,
        "right_only": other - both,
        "neither": neither,
        "agreement": (both + neither) / n,
        "kappa": (n * (both + neither) - expected) / denominator
        if denominator
        else None,
    }


def compare(data):
    proposals = data["opus_v1"]
    keys = {
        (source, i)
        for source, row in proposals.items()
        for i in range(1, len(row["stances"]) + 1)
    }
    counts = dict.fromkeys(keys, 0)
    for index in range(1, 4):
        votes = data[f"votes{index}"]
        by_key = {(v["source_id"], v["stance_n"]): v["real_stance"] for v in votes}
        if (
            len(by_key) != len(votes)
            or by_key.keys() != keys
            or not set(by_key.values()) <= {"yes", "no"}
        ):
            raise ValueError(
                "Require one binary vote per canonical proposal per verifier"
            )
        for key, choice in by_key.items():
            counts[key] += choice == "yes"
    present = {s for (s, _), n in counts.items() if n >= 2}
    groups = {"v1": {s: s in present for s in proposals}}
    for name in ("coderA_opus", "coderB_sonnet"):
        if any(not isinstance(row["stances"], list) for row in data[name].values()):
            raise ValueError("Require explicit stance lists")
        groups[name] = {s: bool(row["stances"]) for s, row in data[name].items()}
    if "panel" in data:
        groups["panel"] = data["panel"]
    return {
        "unit": "passage with any stance",
        "panel": "included" if "panel" in groups else "pending",
        "proposed": len(keys),
        "strong": sum(n == 3 for n in counts.values()),
        "weak": sum(n == 2 for n in counts.values()),
        "pairs": {
            f"{a} vs {b}": agreement(groups[a], groups[b])
            for a, b in combinations(groups, 2)
        },
    }


def panel_presence(blind, union, votes):
    """Project resolved union items onto all original passages, including empty ones."""
    by_text = {(r["host_question"], r["answer_turn"]): key for key, r in blind.items()}
    if len(by_text) != len(blind):
        raise ValueError("Ambiguous passage identity")
    items = {r["item_id"]: by_text[(r["question"], r["passage"])] for r in union}
    ids = {v["item_id"] for v in votes}
    if len(items) != len(union) or ids != items.keys() or len(ids) != len(votes):
        raise ValueError("Panel coverage must be exact")
    result = dict.fromkeys(blind, False)
    for vote in votes:
        decision = vote["panel_real_stance"]
        if decision == "yes":
            result[items[vote["item_id"]]] = True
        elif decision != "no":
            raise ValueError("Unresolved presence decision")
    return result
