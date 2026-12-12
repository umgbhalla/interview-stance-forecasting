"""Second-look comparisons only. The registered result is read-only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .host_eval import sha
from .paths import loss
from .score import cluster_weights
from .terminal_eval import LABELS, WINDOWS, align, forecast, questions, require
from .transform.tables import embed

INDEX = "635e03678dd1e8752024f07addde236e81b13c4fad9d205001eb19b63093e71b"
PRIMARY = Path("reports/terminal")


def frozen(path, digest):
    require(sha(path) == digest, "Frozen input mismatch")
    return path


def host_inputs(pairing, release, context):
    pins = json.loads(
        frozen(
            PRIMARY / "inputs.json",
            "b7ebb818335fca3ed1dc73001990c04ba6eaff7066bbfd395e61f0e0102ca10d",
        ).read_text()
    )
    coverage = json.loads(
        frozen(pairing / "manifest.json", pins["pairing"]).read_text()
    )["coverage"]
    topics = pd.DataFrame(
        json.loads(
            frozen(release / "host-topics-sealed.json", pins["topics"]).read_text()
        )
    )
    cross = pd.read_parquet(
        frozen(context / "occasion-sealed-episodes.parquet", pins["crosswalk"])
    )
    occ = pd.read_parquet(frozen(context / "occasion-sealed.parquet", pins["occasion"]))
    keys = ["episode_id", "appearance_id", "date"]
    paired = pd.DataFrame([s for s in coverage if s["status"] == "paired"])[keys]
    require(
        len(cross.merge(paired, on=keys, validate="one_to_one")) == 10
        and len(cross.merge(occ, validate="many_to_one")) == 10,
        "Appearance mismatch",
    )
    q = questions(coverage, topics, occ).merge(
        occ[["appearance_id", "date", "medium", "host_stance_prior"]],
        on=["appearance_id", "date"],
        validate="many_to_one",
    )
    index = json.loads(frozen(pairing / "blind-index.json", INDEX).read_text())
    require(index["manifest_sha256"] == pins["pairing"], "Pairing mismatch")
    texts = {}
    for entry in index["files"]:
        if not entry["path"].endswith("/questions.json"):
            continue
        batch = json.loads(frozen(pairing / entry["path"], entry["sha256"]).read_text())
        for item in batch:
            require(item["question_id"] not in texts, "Repeated host question")
            texts[item["question_id"]] = item["host_question"]
    require(
        len(q) == len(texts) == 173 and set(texts) == set(q.question_id),
        "Missing host inputs",
    )
    ordered = sorted(texts)
    vectors = np.vstack(
        [
            embed([texts[k] for k in ordered[i : i + 32]])
            for i in range(0, len(ordered), 32)
        ]
    )
    q["q_embedding"] = q.question_id.map(dict(zip(ordered, vectors, strict=True)))
    q["topic"] = q.ref_topic_leaf
    # The P7 transformation uses no tour feature. Only appearance identity
    # is needed for grouping and the disjoint-prefix assertion.
    q["tour_id"] = q.appearance_id
    return q, pins


def holm(p):
    keys = sorted(p, key=p.get)
    adjusted = np.maximum.accumulate(
        [p[k] * (len(keys) - i) for i, k in enumerate(keys)]
    )
    return {k: float(min(1, v)) for k, v in zip(keys, adjusted, strict=True)}


def summarize(rows):
    w = rows.weight.to_numpy()
    draws = cluster_weights(rows.appearance_id) * w
    y = rows.sign.to_numpy(dtype=int) < 0
    p = rows.secondary.to_numpy()
    ll = loss(rows.sign, p)
    bins = np.minimum((p * 10).astype(int), 9)
    result = {
        "log_loss": float(np.average(ll, weights=w)),
        "brier": float(np.average((p - y) ** 2, weights=w)),
        "ece": float(abs(np.bincount(bins, weights=w * (p - y))).sum() / w.sum()),
        "questions": rows.question_id.nunique(),
        "appearances": rows.appearance_id.nunique(),
        "stances": len(rows),
    }
    losses = {
        "M0": loss(rows.sign, rows.M0.to_numpy()),
        "M1": loss(rows.sign, rows.M1.to_numpy()),
        "secondary": ll,
    }
    for a, b in [("secondary", "M0"), ("secondary", "M1"), ("M1", "M0")]:
        delta = losses[a] - losses[b]
        sample = draws @ delta / draws.sum(axis=1)
        tails = min(int((sample <= 0).sum()), int((sample >= 0).sum()))
        result[a + "-" + b] = {
            "delta": float(np.average(delta, weights=w)),
            "interval": np.quantile(sample, [0.025, 0.975]).tolist()
            if result["appearances"] >= 2
            else None,
            "p": min(1.0, 2 * (1 + tails) / 1001)
            if result["appearances"] >= 2
            else 1.0,
        }
    return result


def evaluate_secondary(train, q, prob, release, pins, out):
    require(not out.exists(), "Secondary evaluation already reserved")
    require(
        prob.shape == (len(q),)
        and np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all(),
        "Invalid secondary forecast",
    )
    pred = forecast(train, q).assign(secondary=prob)
    labels = pd.read_parquet(
        frozen(release / "labels-sealed.parquet", pins["outcomes"]), columns=LABELS
    )
    rows = align(pred, labels)
    reference = json.loads(
        frozen(
            PRIMARY / "result.json",
            "43ace5a381ffe1f06039fec4b1e4c2e9d24d90760df9596f3bfa7d4d2dcf14b5",
        ).read_text()
    )["scores"]
    groups = {k: rows[rows.window.eq(k)] for k in WINDOWS}
    groups["pooled"] = rows
    for k, g in groups.items():
        require(
            len(g) == reference[k]["stances"]
            and g.question_id.nunique() == reference[k]["questions"]
            and g.appearance_id.nunique() == reference[k]["appearances"],
            "Changed scored cohort",
        )
    out.mkdir(parents=True, exist_ok=False)
    results = {k: summarize(g) for k, g in groups.items()}
    for k, g in results.items():
        require(
            np.isclose(g["M1-M0"]["delta"], reference[k]["delta"], rtol=0, atol=1e-12)
            and np.allclose(
                g["M1-M0"]["interval"], reference[k]["interval"], rtol=0, atol=1e-12
            ),
            "Comparator mismatch",
        )
    results["holm_vs_M0"] = holm(
        {key: results["pooled"][key]["p"] for key in ["M1-M0", "secondary-M0"]}
    )
    (out / "results.json").write_text(
        json.dumps(results, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
