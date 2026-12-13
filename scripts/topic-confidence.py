"""Build the #4935 support table offline from pinned Ben Affleck TRAIN data."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from decode_predict.topic_confidence import gold_matches, summarize


def pinned(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed input: {path.name}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path("data/derived/ben-affleck"))
    parser.add_argument(
        "--primary",
        type=Path,
        default=Path.home() / "projects/decode-predict/decode-predict",
    )
    parser.add_argument(
        "--claims",
        type=Path,
        help="Verified TRAIN links with source_id,item_id,polarity",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/topic-confidence.csv")
    )
    args = parser.parse_args()
    tables = args.tables
    refs = args.primary / "data/derived/ben-affleck"
    split = json.loads(
        pinned(
            tables / "splits.json",
            "61cc1b5634c3cb9bad04babd3207efeefd567a39e7f2265603f4fd819c4d0e04",
        ).read_bytes()
    )
    bank = pd.read_csv(
        pinned(
            Path("research/topic_bank.csv"),
            "4171835a57b68d0504f0908587283c4cca8778ce971dfebb1bb9ce7f9ca4b19a",
        )
    )
    tags = ["ref_topic_parent", "ref_topic_leaf"]
    hosts = pd.read_csv(
        pinned(
            refs / "host_questions_reference.csv",
            "9422576df147f8379ba68acabf761edb38d1411831deabfbd33d8052cf5575be",
        ),
        usecols=["question_id", "episode_id", "date", *tags],
    )
    ref = pd.read_csv(
        pinned(
            refs / "r6_topic_v3_reference.csv",
            "9bea8ee15ff646db71e6e3dcc57f07e4610b2a49bf288ca22f7d9fdddfe04cae",
        ),
        usecols=["source_id", *tags],
    )
    base = pd.read_parquet(
        pinned(
            tables / "pilot-gold-r6/t1.parquet",
            "9929affed4fed972f8b3b1adbbb01718760aa5a2acd457df8442a7dcc3ff385e",
        ),
        columns=["source_id", "episode_id", "date", "stance", "quote"],
    )
    labels = pd.read_parquet(
        pinned(
            tables / "labels-r6-topicv3.parquet",
            "b7b6f3a08391ea1210e0aba3c46cbb7d3c41cf30e2e57eecf1b6409497714014",
        )
    )
    train = set(split["train"])
    if (
        train.intersection(split["held_out"])
        or not base.episode_id.isin(train).all()
        or not hosts.episode_id.isin(train).all()
        or set(base.source_id) != set(ref.source_id)
    ):
        raise ValueError("unexpected TRAIN scope")
    records = base.merge(ref, on="source_id", validate="one_to_one")
    records["sign"] = np.sign(records.stance)
    labels = labels.rename(
        columns={"answer_topic_parent": tags[0], "answer_topic_leaf": tags[1]}
    )
    keys = ["source_id", "episode_id", "date", "sign", "stance", *tags]
    records = records.merge(
        labels[keys + ["eligible_r6", "question_id"]],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if (
        records._merge.eq("right_only").any()
        or not records.loc[records.eligible_r6.eq(True), "question_id"]
        .isin(hosts.question_id)
        .all()
    ):
        raise ValueError("inconsistent frozen labels")
    records["retained"] = records._merge.eq("both")
    records["eligible_r6"] = records.eligible_r6.eq(True)
    proxy = pd.read_csv(
        pinned(
            args.primary / "audit/audit-r6-graded-opus-proxy.csv",
            "249f439edf79081e88fcabd52b017680cb82a2d68140a34fecd08d1b65394993",
        ),
        usecols=["source_id", "human_sign"],
    )
    grades = pd.read_csv(
        pinned(
            refs / "gold100-graded.csv",
            "f6743f9846e5f74be80c6f6240a71fdb2fa6709ca747028b59dc0eccb6c5703c",
        ),
        usecols=[
            "source_id",
            "episode_id",
            "question_id",
            "ref_topic_leaf",
            "gradable",
            "sign",
            "evidence_span",
        ],
    )
    if not grades.episode_id.isin(train).all():
        raise ValueError("gold outside TRAIN")
    turns = pd.read_csv(
        pinned(
            tables.parents[1] / "raw/ben-affleck/gold100-passages.csv",
            "6aba8fad6e214e10f3e2ae688320cfb0bc4addfaf1f94f304dda7131b3dd9c28",
        ),
        usecols=["source_id", "episode_id", "question_id", "answer_turn"],
    )
    grades = grades.merge(
        turns,
        on=["source_id", "episode_id", "question_id"],
        how="left",
        validate="many_to_one",
    )
    if grades.answer_turn.isna().any():
        raise ValueError("unmatched gold passage")
    grades = grades[grades.gradable.eq("yes")]
    in_turn = [
        " ".join(span.split()) in " ".join(turn.split())
        for span, turn in zip(grades.evidence_span, grades.answer_turn, strict=True)
    ]
    gold = gold_matches(records, grades.loc[in_turn])
    print(
        f"Gold100: {len(gold)} matched, {sum(in_turn)} in turn, {len(grades)} graded stances"
    )
    records = records.drop(columns="quote")
    claims = (
        pd.read_csv(args.claims, usecols=["source_id", "item_id", "polarity"])
        if args.claims
        else None
    )
    result = summarize(bank, records, hosts, proxy, gold=gold, claims=claims)
    result.to_csv(args.output, index=False, float_format="%.6f")
    print(result.groupby(["kind", "bin"]).size())


if __name__ == "__main__":
    main()
