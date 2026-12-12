"""Offline TRAIN merge of pinned Opus proposals and three blind Sonnet votes."""

import json
from collections import Counter
from hashlib import sha256
from itertools import combinations

import pandas as pd

from .label_manifest import ROOT
from .transform.turn import BANK

MANIFEST = "a142a36eedfd9ba64d6c6d10a398965a6e6bd25845020d71a58148e36105858a"
EXTRACTOR = "claude-code-opus-5-5"
VERIFIER = "claude-code-sonnet-5-5"


def unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON key")
    return out


def load(path, digest=None, receipts=None):
    raw = path.read_bytes()
    actual = sha256(raw).hexdigest()
    if digest and actual != digest:
        raise ValueError(f"changed input {path.name}")
    if receipts is not None:
        receipts[path.name] = actual
    return json.loads(raw, object_pairs_hook=unique)


def validate(blind, coded):
    if set(blind) != set(coded):
        raise ValueError("turn coverage")
    for key, record in coded.items():
        if record["answer_relation"] not in ("reply", "partial", "dodge", "non_reply"):
            raise ValueError("relation")
        for i, s in enumerate(record["stances"], 1):
            v = s["value"]
            if not (
                type(v) is int
                and -2 <= v <= 2
                and type(s["sign"]) is int
                and s["sign"] in (-1, 0, 1)
                and (s["sign"] == 0) == (v == 0)
                and s["mode"] == "own"
                and type(s["off_target"]) is bool
                and s["topic_code"] in BANK
                and s["target"].strip()
                and s["claim"].strip()
                and s["evidence_span"].strip()
                and s["evidence_span"] in blind[key]["answer_turn"]
            ):
                raise ValueError(f"bad proposal {key} {i}")


def ballot(items, expected):
    out = {}
    for r in items:
        k = (r["source_id"], r["stance_n"])
        if type(k[1]) is not int or k in out:
            raise ValueError("invalid or repeated vote key")
        vote = r["real_stance"]
        sign = r["sign"]
        if vote == "yes" and type(sign) is int and sign in (-1, 0, 1):
            out[k] = sign
        elif vote == "no" and sign is None:
            out[k] = None
        else:
            raise ValueError(f"invalid vote {k}")
    if out.keys() != expected:
        raise ValueError("vote coverage")
    return out


def resolve(votes):
    if len(votes) != 3:
        raise ValueError("need three votes")
    counts = Counter(s for s in votes if s is not None)
    yes = sum(counts.values())
    sign = next((s for s, n in counts.items() if n >= 2), None)
    confidence = {3: "strong", 2: "weak"}.get(yes)
    return {
        "yes_votes": yes,
        "accepted": yes >= 2,
        "confidence": confidence,
        "sign": sign,
        "status": "drop" if yes < 2 else "unresolved" if sign is None else "resolved",
    }


def nominal(units):
    """Krippendorff nominal alpha with pairable units and missing ratings."""
    pooled = Counter()
    disagreements = 0
    for unit in units:
        ratings = [r for r in unit if r is not None]
        if len(ratings) < 2:
            continue
        pooled.update(ratings)
        disagreements += (
            2 * sum(a != b for a, b in combinations(ratings, 2)) / (len(ratings) - 1)
        )
    n = sum(pooled.values())
    expected = sum(c * (n - c) for c in pooled.values())
    return None if not expected else 1 - disagreements * (n - 1) / expected


def reliability(votes):
    return {
        "presence_on_proposals": nominal(
            [[v is not None for v in row] for row in votes]
        ),
        "sign": nominal(votes),
        "sign_pairable": sum(sum(v is not None for v in row) >= 2 for row in votes),
        "one_vs_rest": {
            str(sign): nominal(
                [[None if v is None else v == sign for v in row] for row in votes]
            )
            for sign in (-1, 0, 1)
        },
    }


def fleiss(units):
    """Three fixed raters, nominal categories, including explicit rejections."""
    if not units:
        return None
    if any(len(row) != 3 for row in units):
        raise ValueError("expected three raters")
    pooled = Counter(x for row in units for x in row)
    expected = sum((count / (3 * len(units))) ** 2 for count in pooled.values())
    observed = sum(a == b for row in units for a, b in combinations(row, 2)) / (
        3 * len(units)
    )
    return (observed - expected) / (1 - expected) if expected < 1 else None


def kappa(votes):
    return {
        "n": len(votes),
        "keep_drop": fleiss([[s is not None for s in row] for row in votes]),
        "no_or_sign": fleiss(votes),
    }


def merge_batch(path, entry, appearances):
    receipts = {}
    blind = load(path / "blind.json", entry["sha256"], receipts)
    coded = load(path / "opus_v1.json", receipts=receipts)
    validate(blind, coded)
    proposals = {(k, i): s for k in blind for i, s in enumerate(coded[k]["stances"], 1)}
    ballots = [
        ballot(load(path / f"votes{i}.json", receipts=receipts), proposals.keys())
        for i in (1, 2, 3)
    ]
    turns = []
    labels = []
    ratings = []
    for k, t in blind.items():
        meta = {
            field: t[field]
            for field in (
                "source_id",
                "question_id",
                "episode_id",
                "date",
                "attribution_method",
            )
        }
        meta.update(
            batch=path.name,
            appearance_id=appearances[t["episode_id"]],
            split="train",
            extractor=EXTRACTOR,
            verifier=VERIFIER,
            answer_relation=coded[k]["answer_relation"],
        )
        turns.append(dict(meta, proposals=len(coded[k]["stances"])))
        for i in range(1, len(coded[k]["stances"]) + 1):
            s = proposals[k, i]
            votes = [v[k, i] for v in ballots]
            ratings.append(votes)
            decision = resolve(votes)
            excluded = s["topic_code"].startswith("X") or s["topic_code"] == "N01"
            labels.append(
                {
                    **meta,
                    **s,
                    "stance_id": f"{k}:s:{i}",
                    "stance_n": i,
                    "extractor_sign": s["sign"],
                    "extractor_value": s["value"],
                    "topic_excluded": excluded,
                    "model_eligible": not excluded
                    and not s["off_target"]
                    and decision["status"] == "resolved",
                    "verified_value": None
                    if decision["sign"] is None
                    else decision["sign"] * (abs(s["value"]) or 1),
                    **{
                        f"vote_{j}": "no" if v is None else f"yes:{v}"
                        for j, v in enumerate(votes, 1)
                    },
                    **decision,
                }
            )
    return turns, labels, ratings, receipts


def merge(root=ROOT):
    manifest = load(root / "manifest.json", MANIFEST)
    turns, labels, votes = [], [], []
    receipts = {}
    kappas = {}
    for entry in manifest["batches"]:
        path = (root / entry["file"]).parent
        t, l, v, h = merge_batch(path, entry, manifest["appearances"])
        turns.extend(t)
        labels.extend(l)
        votes.extend(v)
        receipts[path.name] = h
        kappas[path.name] = kappa(v)
    if len(turns) != manifest["turns"] or len({t["source_id"] for t in turns}) != len(
        turns
    ):
        raise ValueError("turn coverage")
    data = pd.DataFrame(labels).astype(
        {"sign": "Int8", "value": "Int8", "verified_value": "Int8"}
    )
    if not data.stance_id.is_unique:
        raise ValueError("stance IDs")
    summary = {
        "manifest": MANIFEST,
        "inputs": receipts,
        "turns": len(turns),
        "proposals": len(labels),
        "status": dict(Counter(s["status"] for s in labels)),
        "alpha": reliability(votes),
        "fleiss": kappas,
        "pooled": kappa(votes),
    }
    for name, frame in [("labels-v1", data), ("turns-v1", pd.DataFrame(turns))]:
        path = root / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path))
        summary[name] = sha256(path.read_bytes()).hexdigest()
    (root / "merge-v1.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print({k: v for k, v in merge().items() if k != "inputs"})
