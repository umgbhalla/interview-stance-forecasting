"""Frozen panel decisions on Gold100 TRAIN splits. No provider calls."""

import csv
import json
from hashlib import sha256

from .brief_score import gate
from .gold_dev import checked
from .panel import ROOT, TEST, frames, packet, presence
from .turn_score import REVIEW, score
from .turn_test_score import MATCH

ASTRA_EXTRA = (3, 5, 6, 8, 9, 10, 36, 39)


def astra():
    return json.loads(
        "".join(
            checked(
                ROOT / "astra_f.json",
                "e9648b48457f00a4ff5b92d58a0f67d89d9201747e0d093bc80fe5c45585828e",
            )
        )
    )


def addendum():
    turns = frames("dev")[0]
    data = astra()
    flat = [(k, s) for k in turns for s in data[k]["stances"]]
    result = {}
    for i in ASTRA_EXTRA:
        k, s = flat[i]
        key = sha256(f"panel-20261212|dev-extra|{i}".encode()).hexdigest()[:16]
        result[key] = {
            "item_id": key,
            "question": turns[k]["host_question"],
            "passage": turns[k]["answer_turn"],
            "target": s["target"],
            "claimed_stance": s["claim"],
            "evidence_span": s["evidence_span"],
        }
    return result


VOTES = {
    "extra": (
        ROOT / "adjudicate-f-addendum_panel.csv",
        "d08f52e96dc2a1da4f88b13807ae52ef315ba9922c86c60dfcfc1e46ef1caf0a",
    ),
    "dev": (
        ROOT / "adjudicate-v2_panel.csv",
        "aa487d18bbe60d5efa8f8754be199401f1be04234a49c53308cc3a0dac34d3d2",
    ),
    "test": (
        TEST / "adjudicate_panel.csv",
        "6d5689dad776a3e66e424c6d0bd0a4e271ef65a849e7810c0885cb1a1e946152",
    ),
}
# Reviewed source claim identities. p = c output, g = proxy, f = Astra.
F_LINKS = {
    0: "g0",
    1: "p0",
    2: "g2",
    4: "p2",
    7: "g3",
    11: "g4",
    12: "g5",
    13: "p6",
    14: "g8",
    15: "g9",
    16: "p10",
    17: "g12",
    18: "g13",
    19: "g14",
    20: "g15",
    21: "p16",
    22: "g17",
    23: "g18",
    24: "p20",
    25: "g19",
    26: "p22",
    27: "g20",
    28: "p24",
    29: "g21",
    30: "p28",
    31: "g24",
    32: "g25",
    33: "g26",
    34: "p31",
    35: "p32",
    37: "p33",
    38: "p35",
    40: "g27",
    41: "g28",
    42: "g29",
    **{i: f"f{i}" for i in ASTRA_EXTRA},
}


def decisions(split, sonnet, tie):
    records = list(csv.DictReader(checked(*VOTES[split])))
    votes = {r["item_id"]: r for r in records}
    keys = addendum() if split == "extra" else packet(split)
    if set(keys) != set(votes) or len(records) != len(keys):
        raise ValueError("wrong panel IDs")
    result = {}
    for key in keys:
        vote = votes[key]
        keep, sign = (
            vote["sonnet3"].split("/")
            if sonnet
            else (vote["panel_real_stance"], vote["panel_sign"])
        )
        if keep == "no":
            continue
        if keep != "yes":
            raise ValueError("unresolved keep vote")
        if sign == "tie" and key == "b7f97304613d56c0":
            sign = str(tie)
        if sign not in {"-1", "0", "1"}:
            raise ValueError("unresolved sign")
        result[key] = int(sign)
    return result


def combine(turns, refs, left, right):
    """Two accepted quotes for a single evaluation count once."""
    if left not in refs or right not in refs:
        return
    a, b = refs[left], refs.pop(right)
    if int(a["sign"]) != int(b["sign"]) or a["source_id"] != b["source_id"]:
        raise ValueError("conflicting duplicate")
    text = turns[a["source_id"]]["answer_turn"]
    spans = [r["evidence_span"] for r in (a, b)]
    start = min(text.index(q) for q in spans)
    end = max(text.index(q) + len(q) for q in spans)
    refs[left] = dict(a, evidence_span=text[start:end])


def build(split, sonnet=False, tie=None, extra=False):
    turns, preds, flat, gold, cases, anchors = frames(split)
    refs = {f"g{i}": s for i, s in enumerate(gold) if s in anchors}
    votes = decisions(split, sonnet, tie)
    for key, (tag, s) in zip(packet(split), cases.items(), strict=True):
        if key in votes:
            refs[tag] = dict(s, sign=votes[key])
    links = {
        i: f"g{j}" for i, j in (MATCH if split == "test" else REVIEW["opus"][1]).items()
    }
    links.update({i: f"p{i}" for i in range(len(flat)) if f"p{i}" in refs})
    if split == "test":
        combine(turns, refs, "p13", "g16")
    else:
        # The proxy already credits the script outcome. Its note identifies the short reply as alternate evidence.
        combine(turns, refs, "g13", "p13")
        combine(turns, refs, "p28", "g23")
        if extra:
            more = decisions("extra", sonnet, tie)
            other = astra()
            proposals = [
                dict(s, source_id=k) for k in turns for s in other[k]["stances"]
            ]
            for key, i in zip(addendum(), ASTRA_EXTRA, strict=True):
                if key in more:
                    refs[f"f{i}"] = dict(proposals[i], sign=more[key])
    return turns, preds, refs, links


def evaluate(turns, data, refs, links):
    positions = {tag: j for j, tag in enumerate(refs)}
    alignment = {i: positions[tag] for i, tag in links.items() if tag in positions}
    result = score(turns, list(refs.values()), data, alignment)
    result["presence"] = presence(turns, data, list(refs.values()))
    for scope in ("in_turn", "full"):
        result[scope]["pass"] = gate(result[scope]["signs"])
    return result


def report(split, extra=False):
    variants = {"sonnet": (True, None)}
    if split == "test":
        variants["panel"] = (False, None)
    else:
        variants.update({"panel_negative": (False, -1), "panel_neutral": (False, 0)})
    output = {}
    for name, (sonnet, tie) in variants.items():
        turns, preds, refs, links = build(split, sonnet, tie, extra)
        output[name] = {"c": evaluate(turns, preds, refs, links)}
        if split == "dev":
            output[name]["f"] = evaluate(turns, astra(), refs, F_LINKS)
    return output


def export_refs():
    """Keep the adjudicated target, sign and quote private, without stale grade fields."""
    for split, root, variants in [
        ("test", TEST, {"panel": (False, None), "sonnet": (True, None)}),
        (
            "dev",
            ROOT,
            {
                "panel_negative": (False, -1),
                "panel_neutral": (False, 0),
                "sonnet": (True, None),
            },
        ),
    ]:
        for name, (sonnet, tie) in variants.items():
            turns, _, refs, _ = build(split, sonnet, tie, extra=split == "dev")
            records = [
                {
                    "reference_id": tag,
                    "source_id": r["source_id"],
                    "question_id": turns[r["source_id"]]["question_id"],
                    "target": r["target"],
                    "evidence_span": r["evidence_span"],
                    "sign": int(r["sign"]),
                }
                for tag, r in refs.items()
            ]
            (root / f"reference-{name}.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )


def main():
    import sys

    if sys.argv[1:] == ["export"]:
        export_refs()
        return
    if sys.argv[1:] not in (["test"], ["dev"], ["dev-extra"]):
        raise SystemExit("specify test, dev, or dev-extra")
    scope = sys.argv[1]
    print(json.dumps(report(scope.split("-")[0], extra=scope == "dev-extra"), indent=2))


if __name__ == "__main__":
    main()
