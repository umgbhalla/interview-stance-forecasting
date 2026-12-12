"""Reference-only TRAIN B3 vectors, name placebo and C6 candidate retrieval."""

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .host_eval import load_train
from .host_features import check_columns
from .host_report import retrieval_cv
from .item_links import read_csv
from .question_slices import estimate
from .transform.tables import embed

PIN = "aab7f430a2dfb46613ae64f02deaa694b4cf681928f027fa5ef7b9ae40f8a7ad"
REF = "9422576df147f8379ba68acabf761edb38d1411831deabfbd33d8052cf5575be"
KEYS = ["question_id", "episode_id", "date", "attribution_method"]
CODES = ["ref_target_type", "ref_topic_parent", "ref_topic_leaf", "ref_is_policy"]
PERSON = re.compile(
    r"\[(?:ACTOR|PERSON|US_POLITICIAN|SPEAKER|HOST|AUTHOR|FILMMAKER|ATHLETE|BUSINESSPERSON|CHARACTER)\]"
)


def scramble(text, key):
    """Keep the role visible but break identity continuity between questions."""

    def nonce(m):
        return m[0] + " Name" + sha256(f"4894|{key}|{m[0]}".encode()).hexdigest()[:10]

    return PERSON.sub(nonce, text)


def format_code(title):
    if re.search(
        r"Fox News|Crossfire|Convention|Face the Nation", title, re.IGNORECASE
    ):
        return "news/political"
    if re.search(
        r"Charlie Rose|Fresh Air|Interview Magazine|Larry King|Full Interview|Film Career",
        title,
        re.IGNORECASE,
    ):
        return "long-form"
    if re.search(
        r"Premiere|Red Carpet|Batman V Superman|The Way Back|Interview - Argo",
        title,
        re.IGNORECASE,
    ):
        return "promo"
    return "unknown"


def inputs(root, tables):
    source = root / "host_inputs_v3.parquet"
    if sha256(source.read_bytes()).hexdigest() != PIN:
        raise ValueError("Unapproved typed input")
    typed = pd.read_parquet(source)
    check_columns(typed, set(KEYS + CODES + ["masked_question"]))
    raw = (tables / "splits.json").read_bytes()
    rules = yaml.safe_load(Path("configs/audits/ben-affleck.yaml").read_text())
    split = json.loads(raw)
    if (
        sha256(raw).hexdigest() != rules["split_sha256"]
        or set(split["train"]) & set(split["held_out"])
        or not typed.episode_id.isin(split["train"]).all()
    ):
        raise ValueError("Outside frozen TRAIN")
    ids = pd.read_csv(
        tables / "audit-eligible-train-host-v1.csv", usecols=["question_id"]
    ).question_id
    q = typed[typed.question_id.isin(ids)].copy()
    if set(q.question_id) != set(typed.question_id) - set(rules["exclude_questions"]):
        raise ValueError("Eligibility mismatch")
    titles = (
        pd.read_csv(tables / "manifest.csv", usecols=["id", "title"])
        .set_index("id")
        .title
    )
    q["q_format"] = q.episode_id.map(titles).map(format_code)
    q["eligible_v3"] = ~q.ref_topic_parent.str.startswith(("X", "N", "S06"))
    return q


def vectors(q):
    check_columns(q, set(KEYS + CODES + ["q_format", "eligible_v3", "masked_question"]))
    plain = q.masked_question.tolist()
    other = [scramble(r.masked_question, r.question_id) for r in q.itertuples()]
    v = q[["question_id", *CODES, "q_format", "eligible_v3"]].copy()
    v["q_embedding"] = list(embed(plain))
    v["q_length"] = q.masked_question.str.split().str.len()
    v["changed"] = np.array(plain) != np.array(other)
    v["scrambled"] = v.q_embedding.copy()
    keys = v.index[v.changed]
    if len(keys):
        new = embed(
            [text for text, changed in zip(other, v.changed, strict=True) if changed]
        )
        for key, vec in zip(keys, new, strict=True):
            v.at[key, "scrambled"] = vec
    codes = pd.get_dummies(v[CODES], columns=CODES, dtype=float)
    v["tag_vector"] = list(codes.to_numpy())
    return v


def proposals(q, reference):
    """Retrieve only. No answer, dimension, polarity or approval inferred."""
    if sha256(reference.read_bytes()).hexdigest() != REF:
        raise ValueError("Reference changed")
    refs = pd.read_csv(reference, usecols=["question_id", "ref_target", *CODES])
    refs["ref_is_policy"] = refs.ref_is_policy.map({"yes": True, "no": False})
    joined = q.loc[q.eligible_v3, ["question_id", *CODES]].merge(
        refs, on=["question_id", *CODES], validate="one_to_one"
    )
    if len(joined) != q.eligible_v3.sum() or joined.ref_target.isna().any():
        raise ValueError("Unexpected reference join")
    bank = read_csv("configs/item_anchors.csv")
    anchors = embed([r["framing_" + side] for r in bank for side in ("pos", "neg")])
    x = embed(joined.ref_target.tolist())
    sims = (x @ anchors.T).reshape(len(x), len(bank), 2).max(axis=2)
    return pd.DataFrame(
        [
            {
                "question_id": key,
                "rank": rank,
                "item_id": bank[j]["item_id"],
                "cosine": s[j],
                "status": "unverified",
            }
            for key, s in zip(joined.question_id, sims, strict=True)
            for rank, j in enumerate(np.argsort(-s, kind="stable")[:5], 1)
        ]
    )


def diagnostics(rows, output):
    lines = [
        "# B3 typed questions · TRAIN only",
        "",
        "Fixed five-neighbor diagnostics on provisional v1 quote signs. All queries use earlier training folds. X and unresolved N targets are excluded.",
        "The placebo appends random-looking identifiers to person roles, preserving type. The reference codes are fixed. This tests embedding sensitivity and cannot test how the independent coder would relabel a changed question.",
        "Brier loss for P(negative) with paired 95% episode bootstrap intervals. Negative tags minus placebo favors reference tags.",
        "",
        "| Track | Sample | Questions | Typed BGE | Placebo BGE | Placebo minus typed | Reference tags minus placebo |",
        "|---|---|---:|---|---|---|---|",
    ]
    for track, data in [
        ("publisher", rows[rows.attribution_method == "publisher_label"]),
        ("inclusive", rows),
    ]:
        data = data.reset_index(drop=True)
        scores, _ = retrieval_cv(data)
        for field in ["scrambled", "tag_vector"]:
            other, _ = retrieval_cv(data.assign(q_embedding=data[field]))
            if not other.source_id.equals(scores.source_id):
                raise ValueError("Unpaired predictions")
            scores[field] = other.p_neg
        scores["changed"] = scores.question_id.isin(data[data.changed].question_id)
        scores.to_csv(output / f"{track}.csv", index=False)
        for name, g in [("changed", scores[scores.changed]), ("all", scores)]:
            y = g.sign.lt(0).astype(float)
            base = (g.p_neg - y) ** 2
            scrambled = (g.scrambled - y) ** 2
            tags = (g.tag_vector - y) ** 2
            values = " | ".join(
                estimate(g, t)
                for t in (base, scrambled, scrambled - base, tags - scrambled)
            )
            lines.append(f"| {track} | {name} | {g.question_id.nunique()} | {values} |")
    (output / "README.md").write_text("\n".join(lines) + "\n")


def build(reference):
    root = Path("data/raw/ben-affleck")
    tables = Path("data/derived/ben-affleck")
    output = Path("runs/typed-questions")
    output.mkdir(parents=True, exist_ok=True)
    q = inputs(root, tables)
    v = vectors(q)
    v.drop(columns=["changed", "scrambled", "tag_vector"]).to_parquet(
        tables / "host_features_v3.parquet", index=False
    )
    proposals(q, reference).to_csv(output / "candidates.csv", index=False)
    labels = load_train(
        root / "host_inputs.parquet", tables, Path("configs/audits/ben-affleck.yaml")
    )
    rows = labels[KEYS + ["source_id", "sign", "stance", "weight"]].merge(
        v, on="question_id", validate="many_to_one"
    )
    if set(rows.question_id) != set(q.question_id):
        raise ValueError("Wrong label universe")
    diagnostics(rows[rows.eligible_v3], output)


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
