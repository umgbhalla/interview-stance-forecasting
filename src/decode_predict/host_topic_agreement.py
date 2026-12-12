"""Assess independent TRAIN host-topic coding before and after resolution."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

ROOT = Path("runs/host-topic")
REFERENCE = (
    Path.home()
    / "projects/decode-predict/decode-predict/data/derived/ben-affleck/host_questions_reference.csv"
)
MANIFEST = "30c6f458dbb0793676ff7bef7183a5869f1f13049acc96a84b704949bafcd98d"
BANK = "b73dece7a8be92c50c26fc5272b4bdaa327cc2bee053e414cafbe606c6f3b3f7"
ORIGINAL = "9422576df147f8379ba68acabf761edb38d1411831deabfbd33d8052cf5575be"


def pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed input {path.name}")
    return raw


def agreement(pairs):
    pairs = list(pairs)
    n = len(pairs)
    if not n:
        raise ValueError("empty comparison")
    observed = sum(a == b for a, b in pairs)
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    chance = sum(v * right[k] for k, v in left.items())
    return {
        "n": n,
        "same": observed,
        "fraction": observed / n,
        "kappa": (observed * n - chance) / (n * n - chance)
        if chance != n * n
        else None,
    }


def compare(left, right, bank):
    if left.keys() != right.keys():
        raise ValueError("mismatched questions")
    return {
        "parent": agreement((bank[v], bank[right[k]]) for k, v in left.items()),
        "leaf": agreement((v, right[k]) for k, v in left.items()),
    }


def index(rows, expected, bank, *, coder=False):
    codes = {}
    for r in rows:
        q = r["question_id"]
        code = r["topic_code"]
        parent = code if r["parent_code"] == "" else r["parent_code"]
        if code not in bank or bank[code] != parent:
            raise ValueError(f"bad code for {q}")
        if coder and r.get("confidence") not in {"high", "medium", "low"}:
            raise ValueError(f"bad confidence for {q}")
        if q in codes:
            raise ValueError(f"duplicate {q}")
        codes[q] = code
    if codes.keys() != set(expected):
        raise ValueError("missing or unexpected questions")
    return codes


def reconcile(a, b, resolved, final, bank):
    diff = {q for q in a if a[q] != b[q]}
    answers = index(resolved, diff, bank)
    codes = index(final, a.keys(), bank)
    for row in final:
        q = row["question_id"]
        if row["source"] != ("resolved" if q in diff else "agree") or codes[
            q
        ] != answers.get(q, a[q]):
            raise ValueError(f"inconsistent final for {q}")
    return codes


def compute(reference=REFERENCE):
    manifest = json.loads(pinned(ROOT / "manifest.json", MANIFEST))
    bank = {
        r["id"]: r["parent"] or r["id"]
        for r in csv.DictReader(
            pinned(Path("research/topic_bank.csv"), BANK).decode().splitlines()
        )
    }
    original = pd.read_csv(
        BytesIO(pinned(reference, ORIGINAL)),
        usecols=["question_id", "ref_topic_parent", "ref_topic_leaf"],
    )
    refs = index(
        original.rename(
            columns={"ref_topic_parent": "parent_code", "ref_topic_leaf": "topic_code"}
        ).to_dict("records"),
        original.question_id,
        bank,
    )
    a, b, final, stats, hashes = {}, {}, {}, {}, {}
    for entry in manifest["batches"]:
        path = ROOT / entry["path"]
        batch = path.parent.name
        ids = [r["question_id"] for r in json.loads(pinned(path, entry["sha256"]))]
        if (
            len(set(ids)) != entry["questions"]
            or len(ids) != len(set(ids))
            or a.keys() & set(ids)
        ):
            raise ValueError("duplicate question in frame")

        def read(name, folder=path.parent):
            source = folder / name
            raw = source.read_bytes()
            hashes[str(source.relative_to(ROOT))] = sha256(raw).hexdigest()
            return json.loads(raw)

        x = index(read("coderA_opus.json"), ids, bank, coder=True)
        y = index(read("coderB_sonnet.json"), ids, bank, coder=True)
        stats[batch] = compare(x, y, bank)
        a.update(x)
        b.update(y)
        final.update(reconcile(x, y, read("resolved.json"), read("final.json"), bank))
    common = final.keys() & refs.keys()
    if len(final) != 347 or len(common) != 94:
        raise ValueError("unexpected overlap")
    original_agreement = compare(
        {q: final[q] for q in common}, {q: refs[q] for q in common}, bank
    )
    return {
        "batches": stats,
        "pooled": compare(a, b, bank),
        "final_vs_original": original_agreement,
        "resolved": sum(a[q] != b[q] for q in a),
        "resolved_to_opus": sum(a[q] != b[q] and final[q] == a[q] for q in a),
        "resolved_to_sonnet": sum(a[q] != b[q] and final[q] == b[q] for q in a),
        "final_counts": dict(sorted(Counter(final.values()).items())),
        "manifest": MANIFEST,
        "original": ORIGINAL,
        "bank": BANK,
        "files": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    print(json.dumps(compute(parser.parse_args().reference), indent=2))


if __name__ == "__main__":
    main()
