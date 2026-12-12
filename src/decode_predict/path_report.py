"""Provisional DEV wiring and synthetic TRAIN replay for the convergence paths."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .host_eval import sha
from .ingest_registry import FREEZE_01
from .paths import FLOORS, check, loss, nested
from .retest import BINS, NoRetestPairs, retest
from .score import cluster_weights

PINS = {
    "dev-host.csv": "10426710761cd96c6b85d9a9c6258cf5fb739e79fad6660ac64e5e4a8c55e643",
    "dev-c-sign.csv": "8bc50788d36160708668412d654dcee2f3fe820242c50dfff4d0a6336de46d02",
    "dev-host-features.parquet": "890b7a76595603befbdffd042607831033cba3eadf48a82ebad504bd93348970",
    "appearance_context.parquet": "aa4b1089b4f9f81b2d94f311f61a587a7272c2cec508402311abade6a1f4c03f",
    "registry.json": FREEZE_01,
}
META = ["source_id", "question_id", "episode_id", "date", "attribution_method"]


def load_dev(labels, features, context):
    registry = context / "ingest-v2/freeze-01/registry.json"
    appearance = context / "appearance_context.parquet"
    host = labels / "dev-host.csv"
    signs = labels / "dev-c-sign.csv"
    for path in (registry, appearance, host, signs, features):
        if sha(path) != PINS[path.name]:
            raise ValueError(f"Changed DEV input {path.name}")
    frozen = json.loads(registry.read_text())
    train = pd.DataFrame(
        [
            {"episode_id": c["id"], "date": c["date"], "tour_id": c["tour_id"]}
            for c in frozen["candidates"]
            if c["id"] in frozen["train"] and not c["sealed"]
        ]
    )
    h = pd.read_csv(host, usecols=META)
    h = h.merge(train, on=["episode_id", "date"], validate="many_to_one")
    if len(h) != 50:
        raise ValueError("DEV metadata disagrees with freeze-01")
    answers = h.merge(pd.read_csv(signs), on=META[:2], validate="one_to_many")
    f = pd.read_parquet(
        features, columns=[*META, "ref_topic_leaf", "ref_topic_parent", "q_embedding"]
    )
    if len(answers) != 38 or len(f.merge(h, on=META, validate="one_to_one")) != len(f):
        raise ValueError("DEV keys disagree")
    x = answers.merge(f, on=META, validate="many_to_one")
    ctx = pd.read_parquet(
        appearance,
        columns=["appearance_id", "date", "medium", "occasion", "host_stance_prior"],
    ).rename(columns={"appearance_id": "episode_id"})
    x = x.merge(ctx, on=["episode_id", "date"], how="left", validate="many_to_one")
    x["source_id"] = x.source_id + "/" + x.stance_n.astype(str)
    x["weight"] = 1 / x.groupby("question_id").source_id.transform("size")
    x = x.assign(topic=x.ref_topic_leaf, split="train")
    check(x)
    return x


def synthetic():
    rows = []
    for i, date in enumerate(pd.date_range("2001-01-01", periods=20, freq="14D")):
        for j in range(3):
            leaf = (j + i // 4) % 5
            q = f"q{i}-{j}"
            for n in range(1 + (j == 0)):
                rows.append(
                    {
                        "source_id": f"{q}-{n}",
                        "episode_id": f"e{i}",
                        "appearance_id": f"e{i}",
                        "tour_id": f"t{i // 2}",
                        "date": str(date.date()),
                        "question_id": q,
                        "split": "train",
                        "attribution_method": "synthetic",
                        "medium": "talk",
                        "occasion": f"o{i % 3}",
                        "host_stance_prior": "unknown",
                        "topic": str(leaf),
                        "ref_topic_leaf": str(leaf),
                        "ref_topic_parent": str(leaf // 2),
                        "q_embedding": np.eye(5)[leaf],
                        "sign": -1 if (leaf < 2) != ((i + n) % 7 == 0) else 1,
                        "weight": 1 / (1 + (j == 0)),
                        "item_id": str(leaf),
                        "mode": "own",
                        "match_type": "SAME_ITEM",
                        "polarity": 1,
                    }
                )
    return pd.DataFrame(rows)


def metrics(g):
    p = g.p_neg.to_numpy()
    y = g.sign.lt(0).to_numpy()
    bins = np.minimum((p * 10).astype(int), 9)
    values = np.column_stack([loss(g.sign, p), (p - y) ** 2])
    residual = (p - y)[:, None] * (bins[:, None] == np.arange(10))
    result = {}
    for cluster in ("episode_id", "tour_id"):
        w = (
            np.vstack([np.ones(len(g)), cluster_weights(g[cluster])])
            * g.weight.to_numpy()
        )
        w /= w.sum(axis=1, keepdims=True)
        draws = np.column_stack([w @ values, np.abs(w @ residual).sum(axis=1)])
        for name, v in zip(["log_loss", "brier", "ece"], draws.T, strict=True):
            result[name] = v[0]
            if g[cluster].nunique() > 1:
                (
                    result[name + "_" + cluster + "_low"],
                    result[name + "_" + cluster + "_high"],
                ) = np.quantile(v[1:], [0.025, 0.975])
    # Retain all linked answers together at each confidence threshold.
    q = (
        g.assign(error=((p >= 0.5) != y) * g.weight, confidence=abs(p - 0.5))
        .groupby("question_id")
        .agg({"error": "sum", "confidence": "first"})
        .sort_values("confidence", ascending=False, kind="stable")
    )
    k = np.arange(1, len(q) + 1)
    curve = pd.DataFrame(
        {"coverage": k / len(q), "risk": q.error.cumsum().to_numpy() / k}
    )
    result.update(
        aurc=curve.risk.mean(), risk80=curve.risk.iloc[int(np.ceil(0.8 * len(q))) - 1]
    )
    cold = []
    for label, part in g.groupby(
        pd.cut(g.prior_answers, [-1, 0, 2, 4, np.inf], labels=BINS), observed=False
    ):
        cold.append(
            {
                "prior": label,
                "questions": part.question_id.nunique(),
                "log_loss": np.average(loss(part.sign, part.p_neg), weights=part.weight)
                if len(part)
                else np.nan,
            }
        )
    missing = g[g.prior_answers.eq(-1)]
    if len(missing):
        cold.append(
            {
                "prior": "unknown",
                "questions": missing.question_id.nunique(),
                "log_loss": np.average(
                    loss(missing.sign, missing.p_neg), weights=missing.weight
                ),
            }
        )
    return result, curve, pd.DataFrame(cold)


def ceiling(rows, oof):
    """Binary agreement on verified, forward-oriented items only."""
    if "item_id" not in rows:
        return {}
    x = rows.loc[
        rows.polarity.eq(1) & rows.match_type.eq("SAME_ITEM") & rows["mode"].eq("own")
    ].copy()
    if x.empty:
        return {}
    x["sign"] = np.where(x.sign.lt(0), -1, 1)
    calls = oof.merge(
        x[["source_id", "item_id"]], on="source_id", validate="many_to_one"
    )
    calls["forced_sign"] = np.where(calls.p_neg.ge(0.5), -1, 1)
    keys = ["path", "episode_id", "item_id"]
    calls = calls.loc[
        calls.groupby(keys).forced_sign.transform("nunique") == 1
    ].drop_duplicates(keys)
    try:
        table = retest(x, calls.rename(columns={"path": "model"}).assign(split="train"))
    except NoRetestPairs:
        return {}
    return table.set_index("model").to_dict("index")


def configs(root):
    specs = {}
    for i in range(7):
        spec = json.loads((root / f"p{i}.json").read_text())
        if spec["id"] != f"P{i}":
            raise ValueError("Path ID mismatch")
        specs[spec["id"]] = spec
    return specs


def report(rows, root, out, *, dev):
    from . import cv, paths, score
    from . import retest as retest_module

    check(rows)
    modules = [paths, cv, score, retest_module]
    if not dev:
        if not rows.attribution_method.eq("synthetic").all():
            raise ValueError("Only synthetic TRAIN can be scored in this replay")
        from . import drift, dynamic_paths, negativity

        modules.extend([dynamic_paths, negativity, drift])
        plugins = {"P3": dynamic_paths.p3, "P4": dynamic_paths.p4}
    specs = configs(root)
    boards = []
    predictions = []
    coverage = []
    cold = []
    decisions = []
    for (attr, medium), g in rows.groupby(["attribution_method", "medium"]):
        g = g.sort_values(["date", "question_id", "source_id"]).reset_index(drop=True)
        track = {"attribution_method": attr, "medium": medium}
        support = dict(
            **track,
            answers=len(g),
            questions=g.question_id.nunique(),
            dates=g.date.nunique(),
            episodes=g.episode_id.nunique(),
        )
        boards.append(
            dict(
                **support,
                path="P5",
                status="unavailable",
                reason="0 verified shared items, need 30",
            )
        )
        if dev or support["dates"] < 8:
            for key in [*FLOORS, "P1", "P2", "P3", "P4", "P6", "selected"]:
                boards.append(
                    dict(
                        **support,
                        path=key,
                        status="support only",
                        reason="provisional DEV, incomplete alpha and fewer than eight dates"
                        if dev
                        else "fewer than eight dates",
                    )
                )
            continue
        oof, events = nested(g, specs, plugins)
        decisions.extend([{**track, **event} for event in events])
        predictions.append(oof.assign(**track))
        ratios = ceiling(g, oof)
        for path, part in oof.groupby("path"):
            metrics_row, risk, by_count = metrics(part)
            boards.append(
                dict(
                    **support,
                    path=path,
                    status="synthetic",
                    oof_answers=len(part),
                    oof_questions=part.question_id.nunique(),
                    **metrics_row,
                    **ratios.get(path, {}),
                )
            )
            coverage.append(risk.assign(**track, path=path))
            cold.append(by_count.assign(**track, path=path))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    pd.DataFrame(boards).reindex(
        columns=list(
            dict.fromkeys(
                [k for row in boards for k in row]
                + ["log_loss", "brier", "ece", "aurc", "risk80", "ceiling_share"]
            )
        )
    ).to_csv(out / "scoreboard.csv", index=False)
    if predictions:
        for name, parts in [
            ("predictions", predictions),
            ("risk-coverage", coverage),
            ("cold-start", cold),
        ]:
            pd.concat(parts, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
        (out / "decisions.json").write_text(
            json.dumps(decisions, indent=2, sort_keys=True)
        )
    files = [Path(m.__file__) for m in modules]
    files.extend([Path(__file__), Path("scripts/paths.py")])
    manifest = {
        "mode": "provisional DEV support only" if dev else "synthetic TRAIN",
        "alpha": None,
        "eligible_for_promotion": False,
        "inputs": PINS if dev else {},
        "configs": {f"p{i}": sha(root / f"p{i}.json") for i in range(7)},
        "code": {str(p.parent.name + "/" + p.name): sha(p) for p in files},
        "outputs": {p.name: sha(p) for p in out.iterdir()},
        "ceiling": "unavailable without verified item retests"
        if dev
        else "binary retest on synthetic items",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )
