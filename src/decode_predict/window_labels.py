"""Package frozen V1 decisions for an authorized operator. No model join or scoring."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from . import v1_merge as v1
from .host_topic_agreement import BANK, index, pinned

PAIRING = "7dbd4325c3413c1df39176ce842304635a9a24a1ff64d0a06fd0bfc87cd41756"
INDEX = "635e03678dd1e8752024f07addde236e81b13c4fad9d205001eb19b63093e71b"
MERGER = "06d4cc25614e53dd9635cc98a1c3416b9f185793181dfe75a7f62404f2bbbbd1"


def batch(inputs, outputs, digest, appearances, window):
    """Use the unchanged TRAIN batch reader with a private, temporary file layout."""
    with TemporaryDirectory() as tmp:
        stage = Path(tmp) / outputs.name
        stage.mkdir()
        for file in [
            "blind.json",
            "opus_v1.json",
            "votes1.json",
            "votes2.json",
            "votes3.json",
        ]:
            source = (inputs if file == "blind.json" else outputs) / file
            (stage / file).symlink_to(source.resolve(strict=True))
        turns, labels, _, hashes = v1.merge_batch(
            stage, {"sha256": digest}, appearances
        )
    for group in (turns, labels):
        for row in group:
            row.update(split=window, window=window)
    return turns, labels, hashes


def topics(questions, final, digest, bank):
    ids = [r["question_id"] for r in v1.load(questions, digest)]
    rows = v1.load(final)
    if len(ids) != len(set(ids)) or any(
        r["source"] not in {"agree", "resolved"} for r in rows
    ):
        raise ValueError("invalid topic coverage or provenance")
    codes = index(rows, ids, bank)
    return [
        {
            "question_id": q,
            "topic_code": code,
            "parent_code": bank[code],
            "source": r["source"],
        }
        for r in rows
        for q, code in [(r["question_id"], codes[r["question_id"]])]
    ]


def frames(turns, labels, hosts):
    data = pd.DataFrame(labels).astype(
        {"sign": "Int8", "value": "Int8", "verified_value": "Int8"}
    )
    if not data.stance_id.is_unique or len({t["source_id"] for t in turns}) != len(
        turns
    ):
        raise ValueError("duplicate proposal or turn")
    questions = {t["question_id"] for t in turns}
    if len(questions) != len(hosts) or questions != {r["question_id"] for r in hosts}:
        raise ValueError("host coverage")
    return data


def assemble(pairing, runs):
    pinned(Path(v1.__file__), MERGER)
    bank = {
        r["id"]: r["parent"] or r["id"]
        for r in csv.DictReader(
            pinned(Path("research/topic_bank.csv"), BANK).decode().splitlines()
        )
    }
    manifest = v1.load(pairing / "manifest.json", PAIRING)
    packet = v1.load(pairing / "blind-index.json", INDEX)
    files = {r["path"]: r for r in packet["files"]}
    if (
        packet["manifest_sha256"] != PAIRING
        or len(files) != 10
        or len(manifest["coverage"]) != 31
    ):
        raise ValueError("unexpected pairing coverage")
    appearances = {}
    links = set()
    for row in manifest["coverage"]:
        if row["status"] != "paired":
            continue
        ep = row["episode_id"]
        if not row["appearance_id"] or ep in appearances:
            raise ValueError("appearance mapping")
        appearances[ep] = row["appearance_id"]
        for link in row["links"]:
            links.add((row["window"], ep, link["turn_id"], link["question_id"]))
    turns, labels, hosts = [], [], []
    receipt = {
        "pairing": PAIRING,
        "index": INDEX,
        "merger": MERGER,
        "inputs": {},
        "counts": {},
    }
    for window, n, expected in [("W_A", 1, 5), ("W_B", 4, 168)]:
        window_topics = []
        for i in range(1, n + 1):
            name = f"batch-{i:03d}"
            folder = Path(window) / name
            blind = files[f"{window}/label-scale/{name}/blind.json"]
            questions = files[f"{window}/host-topic/{name}/questions.json"]
            t, l, h = batch(
                (pairing / blind["path"]).parent,
                runs / "sealed-label" / folder,
                blind["sha256"],
                appearances,
                window,
            )
            final = runs / "sealed-topic" / folder / "final.json"
            host = topics(pairing / questions["path"], final, questions["sha256"], bank)
            if len(t) != blind["count"] or len(host) != questions["count"]:
                raise ValueError("packet coverage")
            h["final.json"] = sha256(final.read_bytes()).hexdigest()
            receipt["inputs"][str(folder)] = h
            turns.extend(t)
            labels.extend(l)
            window_topics.extend(host)
        ids = {t["question_id"] for t in turns if t["window"] == window}
        if len(ids) != expected or ids != {r["question_id"] for r in window_topics}:
            raise ValueError("window coverage")
        hosts.extend(window_topics)
        eligible = [r for r in labels if r["window"] == window and r["model_eligible"]]
        receipt["counts"][window] = {
            "eligible_stances": len(eligible),
            "eligible_questions": len({r["question_id"] for r in eligible}),
        }
    if len(turns) != 173 or links != {
        (t["window"], t["episode_id"], t["source_id"], t["question_id"]) for t in turns
    }:
        raise ValueError("pairing mismatch")
    return frames(turns, labels, hosts), hosts, receipt


def publish(data, hosts, receipt, out):
    out.mkdir(parents=True, exist_ok=False)
    label = out / "labels-sealed.parquet"
    topic = out / "host-topics-sealed.json"
    data.to_parquet(label, index=False)
    pd.testing.assert_frame_equal(data, pd.read_parquet(label))
    topic.write_text(json.dumps(hosts, sort_keys=True, indent=2) + "\n")
    receipt["sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in (label, topic)
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("sha256", "counts")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairing", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        publish(*assemble(args.pairing, args.runs), args.output)
    except Exception as exc:  # noqa: BLE001 - do not print private data from validation errors
        trace = exc.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        raise SystemExit(
            f"Packaging failed ({type(exc).__name__}) in {trace.tb_frame.f_code.co_name} at line {trace.tb_lineno}"
        ) from None


if __name__ == "__main__":
    main()
