"""Paired TRAIN replay with the original paths, replacing only host codes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .host_eval import sha
from .paths import loss
from .score import cluster_weights
from .v1_run import HASHES, load, run

INPUTS = "30c6f458dbb0793676ff7bef7183a5869f1f13049acc96a84b704949bafcd98d"
CROSSWALK = "de518a9f8a7b74345895935c3d8715ad379670157954db3c1e3eadfdeb8eefb8"
BANK = "b73dece7a8be92c50c26fc5272b4bdaa327cc2bee053e414cafbe606c6f3b3f7"
PINS = Path("reports/paths/host-topics/pins.json")


def codes(records, bank, expected):
    x = (
        pd.DataFrame(records)
        .set_index("question_id", verify_integrity=True)
        .sort_index()
    )
    if set(x.index) != set(expected) or not x.topic_code.isin(bank).all():
        raise ValueError("Unexpected host IDs or codes")
    parent = x.topic_code.map(bank)
    actual = x.parent_code.replace("", np.nan).fillna(x.topic_code)
    if not actual.eq(parent).all():
        raise ValueError("Invalid parent")
    return pd.DataFrame({"leaf": x.topic_code, "parent": parent})


def concordance(a, b, scope):
    if not a.index.equals(b.index):
        raise ValueError("Mismatched question IDs")
    result = {"scope": scope, "questions": len(a)}
    for level in ("parent", "leaf"):
        result[level + "_matches"] = int(a[level].eq(b[level]).sum())
        result[level + "_kappa"] = cohen_kappa_score(a[level], b[level])
    return result


def read_topics(root, host):
    bankfile = Path("research/topic_bank.csv")
    if (
        sha(bankfile) != BANK
        or sha(root / "manifest.json") != INPUTS
        or sha(host) != HASHES[host.name]
    ):
        raise ValueError("Changed topic inputs")
    bank = {
        r.id: r.parent or r.id
        for r in pd.read_csv(bankfile, keep_default_na=False).itertuples()
    }
    manifest = json.loads((root / "manifest.json").read_text())
    pins = json.loads(PINS.read_text())
    batches = []
    stats = []
    for batch in manifest["batches"]:
        path = root / batch["path"]
        if sha(path) != batch["sha256"]:
            raise ValueError("Changed question batch")
        ids = [r["question_id"] for r in json.loads(path.read_text())]
        folder = path.parent

        def read(name, keys, folder=folder):
            f = folder / (name + ".json")
            if sha(f) != pins[str(f.relative_to(root))]:
                raise ValueError("Changed host coding")
            return codes(json.loads(f.read_text()), bank, keys)

        a, b, final = (
            read(name, ids) for name in ["coderA_opus", "coderB_sonnet", "final"]
        )
        diff = a.leaf.ne(b.leaf)
        resolver = read("resolved", a.index[diff])
        if not final.equals(pd.concat([a[~diff], resolver]).sort_index()):
            raise ValueError("Final host codes differ from blind resolution")
        stats.append(concordance(a, b, folder.name))
        batches.append((a, b, final))
    a, b, final = (
        pd.concat(parts, verify_integrity=True).sort_index()
        for parts in zip(*batches, strict=True)
    )
    stats.append(concordance(a, b, "pooled"))
    old = (
        pd.read_parquet(
            host, columns=["question_id", "ref_topic_leaf", "ref_topic_parent"]
        )
        .set_index("question_id")
        .rename(columns={"ref_topic_parent": "parent", "ref_topic_leaf": "leaf"})
    )
    overlap = old.index.intersection(final.index)
    if len(overlap) != 94 or len(final) != 347:
        raise ValueError("Changed reference coverage")
    stats.append(
        concordance(final.loc[overlap], old.loc[overlap], "original references")
    )
    return final, pd.DataFrame(stats)


def assign_topics(rows, final):
    x = rows.copy()
    topic = x.question_id.map(final.leaf)
    parent = x.question_id.map(final.parent)
    if topic.isna().any() or parent.isna().any():
        raise ValueError("Missing final topic")
    screened = parent.str.startswith(("X", "N"))
    x["ref_topic_parent"] = parent.mask(screened, "missing")
    x["topic"] = x["ref_topic_leaf"] = topic.mask(screened, "missing")
    return x


def paired_change(old, new):
    fields = ["fold", "source_id", "path"]
    a = old.set_index(fields, verify_integrity=True).sort_index()
    b = new.set_index(fields, verify_integrity=True).sort_index()
    fixed = ["episode_id", "tour_id", "weight", "sign", "question_id", "fit_end"]
    if not a[fixed].equals(b[fixed]):
        raise ValueError("Changed labels, folds or weights")
    x = a.reset_index()
    x["delta"] = loss(b.sign, b.p_neg.to_numpy()) - loss(a.sign, a.p_neg.to_numpy())
    results = []
    for fold, g in [("pooled", x), *x.groupby("fold")]:
        for name, p in g.groupby("path"):
            w = cluster_weights(p.episode_id) * p.weight.to_numpy()
            draws = (w @ p.delta) / w.sum(axis=1)
            lo, hi = (
                np.quantile(draws, [0.025, 0.975])
                if p.episode_id.nunique() > 1
                else (np.nan, np.nan)
            )
            results.append(
                {
                    "fold": fold,
                    "path": name,
                    "questions": p.question_id.nunique(),
                    "change": np.average(p.delta, weights=p.weight),
                    "low": lo,
                    "high": hi,
                }
            )
    return pd.DataFrame(results)


def replay(scale, topics, folder, out):
    host = Path("data/raw/ben-affleck/host_inputs_v3.parquet")
    occasion = folder / "occasion-v1.parquet"
    cross = folder / "occasion-v1-episodes.parquet"
    labels = scale / "labels-v1.parquet"
    if (
        sha(cross) != CROSSWALK
        or sha(labels) != HASHES[labels.name]
        or sha(occasion) != HASHES[occasion.name]
    ):
        raise ValueError("Changed TRAIN inputs")
    final, stats = read_topics(topics, host)
    keys = ["episode_id", "appearance_id", "date"]
    ids = pd.read_parquet(labels, columns=[*keys, "question_id", "model_eligible"])
    ids = ids[ids.model_eligible]
    lookup = pd.read_parquet(cross)
    if (
        set(ids.question_id) != set(final.index)
        or len(ids.merge(lookup, on=keys, validate="many_to_one")) != 670
        or len(lookup.merge(pd.read_parquet(occasion), validate="many_to_one")) != 44
    ):
        raise ValueError("Changed episode crosswalk")
    rows = load(
        scale,
        occasion,
        host,
        Path("data/derived/ben-affleck/audit-eligible-train-host-v1.csv"),
    )
    updated = assign_topics(rows, final)
    eligible = updated.topic.ne("missing")
    out.mkdir(parents=True, exist_ok=False)
    stats.to_csv(out / "agreement.csv", index=False)
    for name, x in [
        ("original", rows),
        ("updated", updated),
        ("old-screened", rows[eligible]),
        ("new-screened", updated[eligible]),
    ]:
        run(x, out / name)
        if name == "original":
            expected = json.loads(
                Path("reports/paths/train-v1/manifest.json").read_text()
            )
            if not all(
                sha(out / name / file) == digest
                for file, digest in expected["outputs"].items()
            ):
                raise ValueError("Frozen baseline did not reproduce")
    for left, right in [("original", "updated"), ("old-screened", "new-screened")]:
        a, b = (
            pd.read_csv(out / d / "predictions.csv").query("scope=='full'")
            for d in (left, right)
        )
        paired_change(a, b).to_csv(out / (right + "-change.csv"), index=False)
    receipt = {
        "topic_inputs": INPUTS,
        "coding_files": sha(PINS),
        "topic_bank": BANK,
        "crosswalk": CROSSWALK,
        "runner": sha(Path(__file__)),
        "baseline_commit": "861bdc6e1cf4d335989f2a4e5522f90e38953b7e",
        "files": {
            str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()
        },
    }
    (out / "receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
