"""Project frozen label and question codes for the public v2 dataset. No scoring."""

import csv
import json
import re
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd

from .host_topic_agreement import BANK, index, pinned
from .public_labels import FIELDS, IDS, ROOT

TRAIN = "399643bda8762812919a34250b2760d2646a0fc8a0dbe71921e9b2797e8a3147"
SEALED = "9cdeab815e7c35608d7ca4b52cbbc94cda22545ec83141b5e51406ce10bd4d1e"
TOPICS = {
    "train": "c4de0193bc117bcafc5c2dd203ecc1c4dcbf3dba11cf46052e3a52b18f33f52b",
    "sealed": "7235b2b57008a8984d1a4b0d0ef438bb5f071195bd30d8323dc1b0ee1ddfb4e0",
}
FRAME = {
    "sealed": "22867640408e643745fa0d216ae104a0a1f1444bdac8474a81ee91e8f30af7cd",
    "train": "b9b14498afd1721684e9dc56137ca7a84c9e6b036ba499a9ddd4b5c7d36a4542",
}
CATEGORIES = {
    "invites": {"positive", "negative", "neutral"},
    "tone": {"hostile", "neutral", "warm"},
    "qtype": {"opinion", "story", "fact", "none"},
}
SOURCE = {"agree", "resolved"}
VOTES = ["vote_1", "vote_2", "vote_3"]


def check_csv(raw):
    rows = csv.reader(StringIO(raw.decode()), strict=True)
    header = next(rows)
    if len(set(header)) != len(header):
        raise ValueError("Duplicate columns")
    maximum = 0
    for row in [header, *rows]:
        if len(row) != len(header) or any(
            not re.fullmatch(r"[A-Za-z0-9_.:-]{1,40}", x) for x in row
        ):
            raise ValueError("Unexpected CSV field")
        maximum = max(maximum, *map(len, row))
    return maximum


def framing(rows, ids, digest):
    ordered = sorted(rows, key=lambda r: r["question_id"])
    if len(rows) != len(ids) or {r["question_id"] for r in rows} != ids:
        raise ValueError("Framing coverage")
    for r in rows:
        if r["source"] not in SOURCE or any(
            r[k] not in v for k, v in CATEGORIES.items()
        ):
            raise ValueError("Unknown framing code")
    encoded = json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()
    if sha256(encoded).hexdigest() != digest:
        raise ValueError("Changed framing")
    return pd.DataFrame(ordered, columns=["question_id", *CATEGORIES, "source"])


def proposals():
    cols = [
        *IDS,
        "extractor_sign",
        *VOTES,
        "status",
        "model_eligible",
        "off_target",
        "topic_code",
        "split",
    ]
    df = pd.read_parquet(
        BytesIO(pinned(ROOT / "label-scale/labels-v1.parquet", TRAIN)), columns=cols
    )
    if len(df) != 917 or not df.stance_id.is_unique or not df.split.eq("train").all():
        raise ValueError("Proposal coverage")
    if not df[VOTES].isin(["no", "yes:-1", "yes:0", "yes:1"]).all().all():
        raise ValueError("Vote code")
    state = df.status.map(
        {"drop": "rejected", "unresolved": "unresolved", "resolved": "accepted"}
    )
    df["decision"] = state
    reason = state.copy()
    reason.loc[state == "accepted"] = "eligible"
    for mask, code in [
        (df.off_target, "off_target"),
        (df.topic_code.str.startswith("X"), "X"),
        (df.topic_code.eq("N01"), "N01"),
    ]:
        reason.loc[reason.eq("eligible") & mask] = code
    if not reason.eq("eligible").equals(df.model_eligible) or reason.isna().any():
        raise ValueError("Eligibility mismatch")
    df["eligibility_reason"] = reason
    return df[[*IDS, "extractor_sign", *VOTES, "decision", "eligibility_reason"]]


def sealed_labels(topics, bank):
    raw = pinned(ROOT / "window-release/labels-sealed.parquet", SEALED)
    rows = pd.read_parquet(BytesIO(raw), columns=[*FIELDS, "window", "model_eligible"])
    rows = rows.loc[rows.model_eligible].copy()
    if (
        not rows.stance_id.is_unique
        or not rows.sign.isin([-1, 0, 1]).all()
        or not rows.topic_code.isin(bank).all()
    ):
        raise ValueError("Invalid sealed projection")
    groups = rows.groupby("window")
    if groups.size().to_dict() != {
        "W_A": 11,
        "W_B": 119,
    } or groups.question_id.nunique().to_dict() != {"W_A": 4, "W_B": 86}:
        raise ValueError("Window coverage")
    rows["host_topic_code"] = rows.question_id.map(topics)
    rows["host_parent_code"] = rows.host_topic_code.map(bank)
    return rows[[*FIELDS, "host_topic_code", "host_parent_code", "window"]].rename(
        columns={"topic_code": "answer_topic_code"}
    )


def export():
    bank = {
        r["id"]: r["parent"] or r["id"]
        for r in csv.DictReader(
            pinned(Path("research/topic_bank.csv"), BANK).decode().splitlines()
        )
    }
    tables = {"stance-proposals.csv": proposals()}
    for split, path, n, folder in [
        ("train", "host-topic/final.json", 347, "host-framing"),
        ("sealed", "window-release/host-topics-sealed.json", 173, "sealed-framing"),
    ]:
        rows = json.loads(pinned(ROOT / path, TOPICS[split]))
        ids = {r["question_id"] for r in rows}
        if len(ids) != n or any(r["source"] not in SOURCE for r in rows):
            raise ValueError("Topic coverage")
        topics = index(rows, ids, bank)
        tables[f"host-topics-{split}.csv"] = pd.DataFrame(
            rows, columns=["question_id", "topic_code", "parent_code", "source"]
        )
        if split == "sealed":
            tables["labels-sealed.csv"] = sealed_labels(topics, bank)
        records = [
            r
            for p in sorted((ROOT / folder).rglob("batch-*/final.json"))
            for r in json.loads(p.read_bytes())
        ]
        tables[f"framing-{split}.csv"] = framing(records, ids, FRAME[split])
    return tables


if __name__ == "__main__":
    out = ROOT / "public-v2-labels"
    for name, table in export().items():
        raw = table.to_csv(index=False, lineterminator="\n").encode()
        print(name, len(table), check_csv(raw), sha256(raw).hexdigest())
        out.mkdir(exist_ok=True)
        (out / name).write_bytes(raw)
