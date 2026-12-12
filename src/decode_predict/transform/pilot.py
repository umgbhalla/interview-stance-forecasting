"""C4 pilot receipts. Keep text under data/raw and field grades under runs/pilot."""

import csv
import inspect
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from ..audit_design import allocate
from ..host_audit import sign
from . import model

FIELDS = ("speaker", "quote", "topic", "target", "sign", "value")
LIMITS = {"speaker": 0.9, "quote": 0.9, "topic": 0.8, "sign": 0.9}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def prompt_hash(cfg, functions):
    return digest(
        [
            model.BULK,
            cfg,
            *(
                inspect.getsource(f)
                for f in (model.masked, model.request_schema, *functions)
            ),
        ]
    )


def design(frame, seed, size):
    if not 20 <= size <= 30:
        raise ValueError("Pilot must have 20 to 30 units")
    groups = defaultdict(list)
    for key, group in frame.items():
        groups[group].append(key)
    n = allocate({g: len(keys) for g, keys in groups.items()}, size)
    sample = []
    for g, keys in sorted(groups.items()):
        ordered = sorted(keys, key=lambda k: sha256(f"{seed}|{k}".encode()).digest())
        for key in ordered[: n[g]]:
            sample.append(
                {
                    "source_id": key,
                    "stratum": str(g),
                    "N_h": len(keys),
                    "n_h": n[g],
                    "probability": n[g] / len(keys),
                }
            )
    return sample


def save(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Preserve {path} and use a new round")
    else:
        with path.open("x") as f:
            json.dump(data, f, indent=2, sort_keys=True)


def evaluate(rows, fields=FIELDS):
    if not 20 <= len(rows) <= 30 or len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicated pilot")
    for row in rows:
        for key in fields:
            verdict = row[key + "_ok"]
            if (
                verdict not in {"yes", "no", "absent"}
                or not row[key + "_reason"].strip()
            ):
                raise ValueError(f"Missing verdict or reason: {key}")
            if (verdict == "absent") != (row["status"] == "rejected"):
                raise ValueError("Grade every emitted field and explain abstentions")
    emitted = [r for r in rows if r["status"] == "accepted"]
    scores = {key: sum(r[key + "_ok"] == "yes" for r in emitted) for key in fields}
    limits = {**LIMITS, **{k: 0.8 for k in fields if k.startswith("q_")}}
    passed = len(emitted) >= 20 and all(
        scores[k] >= limit * len(emitted) for k, limit in limits.items() if k in fields
    )
    return {
        "sample": len(rows),
        "emitted": len(emitted),
        "correct": scores,
        "passed": passed,
    }


def latest(step):
    return max(
        (
            int(p.stem.split("-")[-1])
            for p in Path("runs/pilot").glob(f"{step}-[0-9]*.json")
        ),
        default=0,
    )


def review(
    root, step, plan, inputs, frame, phash, infer, *, number=None, fields=FIELDS
):
    """Generate one fixed pilot, or verify a completed round before bulk work."""
    folder = Path("runs/pilot")
    folder.mkdir(parents=True, exist_ok=True)
    local = root / "pilot"
    local.mkdir(exist_ok=True)
    sample = design(frame, plan["seed"], plan["size"])
    common = {
        "seed": plan["seed"],
        "frame_hash": digest(frame),
        "input_hash": digest(inputs),
        "sample": sample,
        "step": step,
    }
    save(folder / f"{step}-draw.json", common)
    if number is None:
        number = latest(step)
        if not number:
            raise ValueError(f"Missing graded pilot for {step}")
        verify = True
    else:
        verify = False
    prefix = f"{step}-{number}"
    header = {
        "step": step,
        "round": number,
        "prompt_hash": phash,
        "draw_hash": digest(common),
    }
    receipt = folder / (prefix + ".json")
    sheet = folder / (prefix + ".csv")
    if verify or receipt.exists():
        meta = json.loads(receipt.read_text())
        if any(meta[k] != v for k, v in header.items()):
            raise ValueError(f"Pilot prompt, input or sample changed for {step}")
        results = json.loads((local / (prefix + ".json")).read_text())
        if meta["results_hash"] != digest(results):
            raise ValueError("Pilot output changed")
    else:
        if number != latest(step) + 1:
            raise ValueError("Round starts at 1")
        if number > 1:
            with (folder / f"{step}-{number - 1}.csv").open() as f:
                previous = evaluate(list(csv.DictReader(f)), fields)
                save(
                    folder / f"grades-{step}-{number - 1}.json",
                    {
                        "sha256": sha256(Path(f.name).read_bytes()).hexdigest(),
                        **previous,
                    },
                )
            prev = json.loads((folder / f"{step}-{number - 1}.json").read_text())
            if prev["draw_hash"] != header["draw_hash"] or prev["prompt_hash"] == phash:
                raise ValueError("Keep the draw and revise the prompt before retry")
        results = {r["source_id"]: infer(r["source_id"]) for r in sample}
        save(local / (prefix + ".json"), results)
        save(receipt, {**header, "results_hash": digest(results)})
    template = []
    for entry in sample:
        key = entry["source_id"]
        result = results[key]
        template.append(
            {
                **entry,
                "seed": plan["seed"],
                "prompt_hash": phash,
                "output_hash": digest(result),
                "status": "accepted" if result is not None else "rejected",
                **{k + "_" + suffix: "" for k in fields for suffix in ("ok", "reason")},
            }
        )
    if not sheet.exists() and not verify:
        with sheet.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=template[0])
            w.writeheader()
            w.writerows(template)
        return
    with sheet.open() as f:
        grades = list(csv.DictReader(f))
    if len(grades) != len(template) or any(
        row.get(k) != str(v)
        for row, t in zip(grades, template, strict=True)
        for k, v in t.items()
        if v != ""
    ):
        raise ValueError("Pilot rows do not match the frozen draw")
    summary = evaluate(grades, fields)
    save(
        folder / f"grades-{prefix}.json",
        {"sha256": sha256(sheet.read_bytes()).hexdigest(), **summary},
    )
    print(step, number, phash, summary)
    if verify and not summary["passed"]:
        raise ValueError(f"Failed pilot for {step}")
    return summary


def tag_review(root, step, inputs, attribution, settings, infer, fields, number):
    """Freeze independent draws over distinct TRAIN records for each tagger."""
    plan = {
        "seed": digest(["C4", step, "8eadab8a975f3943d19851e52ebfc159"]),
        "size": 30,
    }
    return review(
        root,
        step,
        plan,
        inputs,
        attribution,
        prompt_hash(settings, [infer]),
        infer,
        number=number,
        fields=fields,
    )


def extraction(root, cfg, rows, number=None):
    import pyarrow.parquet as pq

    from . import extract as e

    answers = {r["source_id"]: r for r in e.chunks(rows)}
    plan = cfg["pilots"]["stance"]
    if "frame_sha256" in plan:
        path = root / "pilot-frame.parquet"
        if not path.exists():
            path = Path("data/derived") / cfg["subject"] / "t1.parquet"
        old = sorted(
            pq.read_table(path).to_pylist(),
            key=lambda r: r["source_id"],
        )
        if digest(old) != plan["frame_sha256"] or any(
            r["source_id"] not in answers for r in old
        ):
            raise ValueError("Unexpected retrospective train frame")
        frame = {
            r["source_id"]: (r["attribution_method"], sign(r["stance"])) for r in old
        }
    else:
        frame = {key: row["source"] for key, row in answers.items()}
    phash = prompt_hash(
        cfg, [e.chunks, e.extract, e.supported, e.masked_evidence, e.classify]
    )

    def infer(key):
        row = answers[key]
        try:
            r = e.extract(root, cfg, row, model.BULK)
        except ValueError as exc:
            if str(exc) != "invalid span":
                raise
            return None
        if r and e.supported(root, cfg, row, r):
            labels = e.classify(root, cfg, row, r, model.BULK)
            if labels["valid"]:
                return {**r, **labels}
        return None

    return review(root, "stance", plan, answers, frame, phash, infer, number=number)


def human_audit(root, out, rows, manifest, records, number, seed):
    """Independent probability draw from the new accepted TRAIN population."""
    from ..audit_design import draw
    from ..host_audit import write_csv

    turns = {(r["episode_id"], r["turn_id"]): r for r in rows}
    urls = {r["id"]: r["url"] for r in manifest}
    design = draw([{**r, "sign": sign(r["stance"])} for r in records], 50, seed)
    selected = {r["source_id"] for r in design if r["selected"]}
    sheet = []
    for r in records:
        episode, turn, _ = r["source_id"].split(":")
        source = turns[episode, int(turn)]
        text = source["text"]
        a, b = r["span_start"], r["span_end"]
        if episode != r["episode_id"] or text[a:b] != r["quote"]:
            raise ValueError("Invalid audit source")
        if r["source_id"] in selected:
            sheet.append(
                {
                    "source_id": r["source_id"],
                    "episode_id": episode,
                    "url": urls[episode],
                    "attribution_method": source["source"],
                    "context": text[max(0, a - 250) : b + 250],
                    "quote": r["quote"],
                    "target": r["target"],
                    "topic": r["topic"],
                    "speaker_ok": "",
                    "quote_ok": "",
                    "target_ok": "",
                    "topic_ok": "",
                    "human_sign": "",
                    "human_value": "",
                    "notes": "",
                }
            )
    path = root / f"audit-stance-r{number}.csv"
    save(
        out / "audit-design.json",
        {"seed": seed, "records_hash": digest(records), "design": design},
    )
    if path.exists():
        with path.open() as f:
            saved = list(csv.DictReader(f))
        if len(saved) != len(sheet) or any(
            old.get(k) != v
            for old, row in zip(saved, sheet, strict=True)
            for k, v in row.items()
            if v
        ):
            raise ValueError("Preserve existing audit")
    else:
        write_csv(path, sheet)
    print(path.resolve(), len(sheet), "of", len(records))


def main():
    import argparse

    import yaml

    from ..ingest import frozen_ingest
    from .extract import run_extraction
    from .tables import embed, write_tracks

    parser = argparse.ArgumentParser()
    parser.add_argument("subject", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--round", type=int)
    group.add_argument("--scale", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.subject.read_text())
    root = Path("data/raw") / cfg["subject"]
    out = Path("data/derived") / cfg["subject"]
    manifest, rows, split, _ = frozen_ingest(root, out, cfg)
    if any(r["episode_id"] not in split["train"] for r in rows):
        raise ValueError("Expected frozen train only")
    if args.scale is None:
        return extraction(root, cfg, rows, args.round)
    number = args.scale
    if number != latest("stance"):
        raise ValueError("Scale only the latest pilot")
    records, *_ = run_extraction(root, cfg, rows)
    save(root / "pilot" / f"scaled-{number}.json", records)
    dest = out / f"pilot-r{number}"
    write_tracks(
        dest,
        records,
        embed([r["question"] for r in records]),
        {r["id"]: r["source"] for r in manifest if r["id"] in split["train"]},
    )
    human_audit(
        root,
        dest,
        rows,
        manifest,
        records,
        number,
        digest(["human", cfg["pilots"]["stance"]["seed"], number]),
    )


if __name__ == "__main__":
    main()
