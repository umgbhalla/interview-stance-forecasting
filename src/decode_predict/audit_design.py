"""Training-only probability audit. Human labels stay separate from model signs."""

import csv
import json
from collections import defaultdict
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from .host_audit import sign, write_csv


def allocate(sizes, size):
    """One per stratum, then proportional to remaining capacity, largest remainder."""
    if (
        not sizes
        or min(sizes.values()) < 1
        or not len(sizes) <= size <= sum(sizes.values())
    ):
        raise ValueError("Sample must cover all nonempty cells and fit the population")
    extra = size - len(sizes)
    capacity = sum(sizes.values()) - len(sizes)
    if not extra:
        return dict.fromkeys(sizes, 1)
    quotas = {k: divmod(extra * (n - 1), capacity) for k, n in sizes.items()}
    counts = {k: 1 + q for k, (q, _) in quotas.items()}
    for k in sorted(quotas, key=lambda k: (-quotas[k][1], k))[
        : size - sum(counts.values())
    ]:
        counts[k] += 1
    return counts


def draw(records, size, seed, *, by_negative=False):
    groups = defaultdict(list)
    seen = {}
    for r in records:
        key = r["source_id"]
        if key in seen or r["sign"] != sign(r["stance"]):
            raise ValueError("Duplicate source or inconsistent sign")
        seen[key] = r["sign"]
        label = r["sign"] < 0 if by_negative else r["sign"]
        groups[r["episode_id"], label].append(key)
    counts = allocate({k: len(v) for k, v in groups.items()}, size)
    result = []
    for cell, ids in sorted(groups.items()):
        population = len(ids)
        n = counts[cell]
        for rank, key in enumerate(
            sorted(ids, key=lambda k: sha256(f"{seed}|{k}".encode()).digest()), 1
        ):
            result.append(
                {
                    "source_id": key,
                    "episode_id": cell[0],
                    "machine_sign": seen[key],
                    "N_h": population,
                    "n_h": n,
                    "rank": rank,
                    "selected": int(rank <= n),
                    "inclusion_probability": n / population,
                    "weight": population / n,
                }
            )
    return result


def corrected_mean(design, machine_loss, human_loss):
    """Estimate a mean on a fixed domain, e.g. one model's outer-CV predictions."""
    index = {r["source_id"]: r for r in design}
    if (
        len(index) != len(design)
        or not machine_loss
        or not machine_loss.keys() <= index.keys()
    ):
        raise ValueError("Invalid prediction domain")
    for key in machine_loss:
        row = index[key]
        p = float(row["inclusion_probability"])
        if (
            not 0 < p <= 1
            or p != int(row["n_h"]) / int(row["N_h"])
            or str(row["selected"]) not in {"0", "1"}
        ):
            raise ValueError("Invalid audit probability or selection")
    sampled = {k for k in machine_loss if int(index[k]["selected"])}
    if not sampled or sampled != human_loss.keys():
        raise ValueError("Require all and only sampled human losses in the domain")
    if not all(isfinite(x) for x in [*machine_loss.values(), *human_loss.values()]):
        raise ValueError("Losses must be finite")
    total = fsum(machine_loss.values())
    adjustment = fsum(
        (human_loss[k] - machine_loss[k]) / float(index[k]["inclusion_probability"])
        for k in sampled
    )
    return {
        "population_n": len(machine_loss),
        "sample_n": len(sampled),
        "machine_mean": total / len(machine_loss),
        "human_subset_mean": fsum(human_loss.values()) / len(sampled),
        "dsl_mean": (total + adjustment) / len(machine_loss),
    }


def audit(subject):
    cfg = yaml.safe_load(subject.read_text())
    plan_path = subject.parent / "audits" / subject.name
    plan = yaml.safe_load(plan_path.read_text())
    root = Path("data/raw") / cfg["subject"]
    out = Path("data/derived") / cfg["subject"]
    raw = (out / "splits.json").read_bytes()
    split = json.loads(raw)
    train = set(split["train"])
    if sha256(raw).hexdigest() != plan["split_sha256"] or train.intersection(
        split["held_out"]
    ):
        raise ValueError("Unexpected training split")
    rows = sorted(
        pq.read_table(root / "host_records.parquet").to_pylist(),
        key=lambda r: r["source_id"],
    )
    if (
        any(r["episode_id"] not in train for r in rows)
        or sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        != plan["frame_sha256"]
    ):
        raise ValueError("Unexpected audit frame")
    exclusions = plan["exclude_questions"]
    if not exclusions.keys() <= {r["question_id"] for r in rows}:
        raise ValueError("Unknown exclusion")
    eligible = [r for r in rows if r["question_id"] not in exclusions]
    design = draw(eligible, plan["size"], plan["seed"])
    selected = {r["source_id"] for r in design if r["selected"]}
    with (out / "manifest.csv").open() as f:
        urls = {r["id"]: r["url"] for r in csv.DictReader(f)}
    sheet = []
    for r in eligible:
        if r["source_id"] in selected:
            sheet.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "source_id",
                            "question_id",
                            "episode_id",
                            "date",
                            "attribution_method",
                            "question",
                            "target",
                            "answer",
                        )
                    },
                    "quote": r["answer"][r["span_start"] : r["span_end"]],
                    "url": urls[r["episode_id"]],
                    "speaker_ok": "",
                    "quote_ok": "",
                    "target_ok": "",
                    "human_sign": "",
                    "notes": "",
                }
            )
    version = plan["version"]
    design_path = out / f"audit-design-{version}.csv"
    if design_path.exists():
        with design_path.open() as f:
            previous = list(csv.DictReader(f))
        if previous != [{k: str(v) for k, v in row.items()} for row in design]:
            raise ValueError("Sampling design changed. Use a new version")
    path = root / f"audit-{version}.csv"
    if path.exists():
        with path.open() as f:
            old = list(csv.DictReader(f))
        if len(old) != len(sheet) or any(
            a.get(k) != str(v)
            for a, b in zip(old, sheet, strict=True)
            for k, v in b.items()
            if v != ""
        ):
            raise ValueError(
                "Existing audit differs. Preserve it and version a new design"
            )
    else:
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sheet[0])
            writer.writeheader()
            writer.writerows(sheet)
    if not design_path.exists():
        write_csv(design_path, design)
    write_csv(
        out / f"audit-eligible-{version}.csv",
        [
            {
                k: r[k]
                for k in (
                    "source_id",
                    "question_id",
                    "episode_id",
                    "attribution_method",
                )
            }
            for r in eligible
        ],
    )
    print(path.resolve(), len(selected), "of", len(eligible))


if __name__ == "__main__":
    import sys

    audit(Path(sys.argv[1]))
