import csv
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from .extract import VALUE, run_extraction
from .model import BULK, CHECK, ask
from .tables import embed, write_tables


def probe(root, topics):
    """Precompute guesses on the fixed vocabulary without transcripts or labels."""

    def predict(pair):
        model, topic = pair
        result = ask(
            root,
            model,
            "Without a transcript, guess the stance of SPEAKER from -2 strongly against to +2 strongly for (0 balanced) on this topic: "
            + topic,
            {"stance": VALUE},
        )
        return {"model": model, "topic": topic, "guess": result["stance"]}

    with ThreadPoolExecutor(5) as pool:
        return list(pool.map(predict, [(m, t) for m in [BULK, CHECK] for t in topics]))


def audit_sheet(path, manifest, rows, audit, checks):
    urls = {r["id"]: r["url"] for r in manifest}
    turns = {(r["episode_id"], r["turn_id"]): r for r in rows}
    result = []
    for r, check in zip(audit, checks, strict=True):
        turn = turns[r["episode_id"], int(r["source_id"].split(":")[1])]
        if turn["text"][r["span_start"] : r["span_end"]] != r["quote"]:
            raise ValueError("span mismatch")
        result.append(
            {
                **r,
                "url": urls[r["episode_id"]],
                "source": turn["source"],
                "context": turn["text"][
                    max(0, r["span_start"] - 150) : r["span_end"] + 150
                ],
                **{
                    "sonnet_" + k: (check or {}).get(k)
                    for k in ("topic", "stance", "hedge", "quote")
                },
                "speaker_ok": "",
                "quote_ok": "",
                "topic_ok": "",
                "stance_ok": "",
                "notes": "",
            }
        )
    if len(result) != 50:
        raise ValueError("Need 50 records to open audit")
    if path.exists():
        with path.open() as f:
            saved = list(csv.DictReader(f))
        if len(saved) != len(result) or any(
            old.get(k) != str(v if v is not None else "")
            for old, new in zip(saved, result, strict=True)
            for k, v in new.items()
            if k != "notes" and not k.endswith("_ok")
        ):
            raise ValueError("Archive the previous audit before replacing it")
        return
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)


def transform(cfg, root, out, split, manifest, rows):
    if len(set(cfg["topics"])) != 30 or "other" in cfg["topics"]:
        raise ValueError("Need 30 fixed topics")
    ids = set(split["train"])
    if ids.intersection(split["held_out"]):
        raise ValueError("overlapping split")
    train = [r for r in rows if r["episode_id"] in ids]
    records, audit, checks, failures = run_extraction(root, cfg, train)
    write_tables(out, records, embed([r["question"] for r in records]))
    guesses = probe(root, [*cfg["topics"], "other"])
    pq.write_table(pa.Table.from_pylist(guesses), out / "probe.parquet")
    path = root / "audit.csv"
    audit_sheet(path, manifest, train, audit, checks)
    print("Hand check pending", path.resolve())
    return failures
