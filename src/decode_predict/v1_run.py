"""Frozen TRAIN run for #5236. Only host text enters the offline encoder."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dynamic_paths import p3, p4
from .host_eval import sha
from .ingest_registry import FREEZE_01
from .origins import TRAIN_STARTS, windows
from .path_report import configs
from .paths import loss
from .rolling import _summarize, evaluate_v1
from .score import cluster_weights
from .stance_train import KEYS, join_v1
from .transform.tables import embed
from .typed_train import PINS

HASHES = {
    "manifest.json": "a142a36eedfd9ba64d6c6d10a398965a6e6bd25845020d71a58148e36105858a",
    "labels-v1.parquet": "399643bda8762812919a34250b2760d2646a0fc8a0dbe71921e9b2797e8a3147",
    "occasion-v1.parquet": "500c8dfb077501e77c2b844b9cfceae2697a559a28b5b6d6fe3d988d72f4fefc",
    "registry.json": FREEZE_01,
    "host_inputs_v3.parquet": PINS["host_inputs_v3.parquet"],
    "audit-eligible-train-host-v1.csv": PINS["audit-eligible-train-host-v1.csv"],
}


def load(root, occasion, host, membership, *, host_codes=None):
    manifest = root / "manifest.json"
    labels = root / "labels-v1.parquet"
    registry = root / "inputs/registry.json"
    for path in [manifest, labels, registry, occasion, host, membership]:
        if sha(path) != HASHES[path.name]:
            raise ValueError(f"Input digest mismatch for {path.name}")
    r = json.loads(registry.read_text())
    meta = pd.DataFrame(
        [
            {"episode_id": a["id"], "date": a["date"], "tour_id": a["tour_id"]}
            for a in r["candidates"]
            if a["id"] in r["train"] and not a["sealed"]
        ]
    )
    ids = ["source_id", *KEYS]
    x = pd.read_parquet(
        labels,
        columns=[
            *ids,
            "stance_id",
            "stance_n",
            "accepted",
            "off_target",
            "sign",
            "confidence",
            "appearance_id",
            "model_eligible",
            "split",
        ],
    )
    if not x.split.eq("train").all() or len(
        x.merge(meta, on=["episode_id", "date"], validate="many_to_one")
    ) != len(x):
        raise ValueError("Outside freeze-01 TRAIN")
    x = x.loc[x.model_eligible].copy()
    if len(x) != 670 or x.question_id.nunique() != 347:
        raise ValueError("Unexpected label cohort")
    text = []
    for b in json.loads(manifest.read_text())["batches"]:
        path = root / b["file"]
        if sha(path) != b["sha256"]:
            raise ValueError("Changed TRAIN batch")
        for key, record in json.loads(path.read_text()).items():
            if key != record["source_id"]:
                raise ValueError("Turn ID mismatch")
            text.append({k: record[k] for k in [*ids, "host_question"]})
    x = x.merge(pd.DataFrame(text), on=ids, how="left", validate="many_to_one")
    if (
        x.host_question.isna().any()
        or x.groupby("question_id").host_question.nunique().gt(1).any()
    ):
        raise ValueError("Missing or inconsistent host question")
    ref = pd.read_parquet(host, columns=[*KEYS, "ref_topic_parent", "ref_topic_leaf"])
    if len(x.merge(ref, on=KEYS)) != x.question_id.isin(ref.question_id).sum():
        raise ValueError("Reference key mismatch")
    if host_codes is not None:
        if (
            set(host_codes.index) != set(x.question_id)
            or not host_codes.index.is_unique
        ):
            raise ValueError("Topics must cover exactly the eligible TRAIN questions")
        x["ref_topic_parent"] = x.question_id.map(host_codes.parent)
        x["ref_topic_leaf"] = x.question_id.map(host_codes.leaf)
    else:
        x = x.merge(ref, on=KEYS, how="left", validate="many_to_one")
    screen = pd.read_csv(membership, usecols=["question_id"]).question_id
    allowed = ~x.question_id.isin(ref.question_id) | x.question_id.isin(screen)
    excluded = ("X", "N") if host_codes is None else ("X",)
    x = x[allowed & ~x.ref_topic_parent.str.startswith(excluded, na=False)].copy()
    if host_codes is not None:
        unknown = x.ref_topic_parent.isin(["N01", "N02"])
        x.loc[unknown, ["ref_topic_parent", "ref_topic_leaf"]] = "missing"
    x = x.merge(
        pd.read_parquet(occasion),
        on=["appearance_id", "date"],
        how="left",
        validate="many_to_one",
    )
    x["episode_id"] = x.appearance_id
    x = x.merge(meta, on=["episode_id", "date"], how="left", validate="many_to_one")
    q = x.drop_duplicates("question_id").sort_values("question_id").copy()
    q["ref_topic_parent"] = q.ref_topic_parent.fillna("missing")
    q["ref_topic_leaf"] = q.ref_topic_leaf.fillna("missing")
    q["topic"] = q.ref_topic_leaf
    texts = q.host_question.tolist()
    q["q_embedding"] = list(
        np.vstack([embed(texts[i : i + 32]) for i in range(0, len(texts), 32)])
    )
    return join_v1(x, q)


def paired(oof):
    """Episode-resampled differences on identical outer answers, relative to persistence."""
    records = []
    for fold, g in [("pooled", oof), *oof.groupby("fold")]:
        base = g[g.path == "P0.persistence"].set_index(
            "source_id", verify_integrity=True
        )
        w = cluster_weights(base.episode_id) * base.weight.to_numpy()
        ref = loss(base.sign, base.p_neg)
        for path, part in g.groupby("path"):
            part = part.set_index("source_id", verify_integrity=True).loc[base.index]
            delta = loss(base.sign, part.p_neg) - ref
            draws = (w @ delta) / w.sum(axis=1)
            low, high = (
                np.quantile(draws, [0.025, 0.975])
                if base.episode_id.nunique() > 1
                else (np.nan, np.nan)
            )
            records.append(
                {
                    "fold": fold,
                    "path": path,
                    "delta_log_loss": np.average(delta, weights=base.weight),
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(records)


def run(rows, out):
    plugins = {"P3": p3, "P4": p4}
    specs = configs(Path("runs/paths"))
    tables = {k: [] for k in ["scores", "predictions", "risk", "cold"]}
    differences = []
    events = []
    support = []

    def save(scope, g, pooled):
        support.append(
            {
                "scope": scope,
                "answers": len(g),
                "questions": g.question_id.nunique(),
                "episodes": g.episode_id.nunique(),
                "dates": g.date.nunique(),
                "weak": g.confidence.eq("weak").sum(),
            }
        )
        if g.date.nunique() < 8:
            return
        scores, oof, decisions, risk, cold = evaluate_v1(
            g, specs, plugins, sign_agreement=116 / 118, pooled=pooled
        )
        if not oof.empty:
            differences.append(paired(oof).assign(scope=scope))
        if scope == "strong-refit":
            scores, risk, cold = [
                t[t.cohort == "strong+weak"].assign(cohort="strong")
                for t in (scores, risk, cold)
            ]
        for name, t in zip(tables, [scores, oof, risk, cold], strict=True):
            tables[name].append(t.assign(scope=scope))
        events.extend([{**d, "scope": scope} for d in decisions])
        if scope == "full" and not oof.empty:
            keep = g.confidence.eq("strong")
            strong = oof.loc[oof.source_id.isin(g.loc[keep, "source_id"])].copy()
            strong["weight"] = 1 / strong.groupby(
                ["path", "question_id"]
            ).source_id.transform("size")
            blocks = [
                (f, v[v.confidence.eq("strong")]) for f, v in windows(g, TRAIN_STARTS)
            ]
            a, b, c = _summarize(g, blocks, strong, decisions, plugins)
            for name, t in zip(["scores", "risk", "cold"], [a, b, c], strict=True):
                tables[name].append(t.assign(scope=scope, cohort="strong-fixed"))

    save("full", rows, True)
    save("reference", rows[rows.topic.ne("missing")], True)
    strong = rows[rows.confidence.eq("strong")].copy()
    strong["weight"] = 1 / strong.groupby("question_id").source_id.transform("size")
    save("strong-refit", strong, True)
    for (a, m), g in rows.groupby(["attribution_method", "medium"]):
        save(a + "/" + m, g, False)
    out.mkdir(parents=True, exist_ok=False)
    for name, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
    pd.concat(differences, ignore_index=True).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(support).to_csv(out / "support.csv", index=False)
    (out / "decisions.json").write_text(
        json.dumps(events, indent=2, sort_keys=True) + "\n"
    )
    files = [
        Path(__file__).with_name(f"{mod}.py")
        for mod in (
            "paths",
            "rolling",
            "origins",
            "path_report",
            "stance_train",
            "dynamic_paths",
            "v1_run",
            "cv",
            "score",
            "negativity",
            "drift",
        )
    ]
    files.extend(
        [
            Path("scripts/run-v1.py"),
            Path("src/decode_predict/transform/tables.py"),
            *Path("runs/paths").glob("p[0-6].json"),
        ]
    )
    manifest = {
        "inputs": HASHES,
        "code_and_configs": {p.name: sha(p) for p in files},
        "outputs": {p.name: sha(p) for p in out.iterdir()},
        "cutoffs": TRAIN_STARTS,
        "sign_agreement": [116, 118],
        "terminal_windows": "sealed",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )
