"""Compare exploratory models on the four registered rolling TRAIN folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from threadpoolctl import threadpool_limits

from decode_predict import framing
from decode_predict.dynamic_paths import _kernel, p3
from decode_predict.host_eval import sha
from decode_predict.ingest_registry import FREEZE_01
from decode_predict.negativity import HierarchicalNegativity, _predict_logistic
from decode_predict.origins import TRAIN_STARTS
from decode_predict.paths import loss
from decode_predict.score import cluster_weights
from decode_predict.tabular import tabpfn_checkpoint
from decode_predict.train_calibration import ROOT, train_rows
from decode_predict.transform.tables import embed
from decode_predict.v1_run import HASHES

CATEGORIES = ["ref_topic_parent", "ref_topic_leaf", "occasion", *framing.FIELDS]
DAY = 365.25
CAP = 10
HALF_LIFE = 5
SHOW_SD = 0.5
METRICS = ("log_loss", "brier", "ece")


def verified(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Changed phase 2 input {path.name}")
    return path


def read_public(folder, name, **kwargs):
    pins = {
        n: h
        for h, n in map(
            str.split, (ROOT / "public-v2/SHA256SUMS").read_text().splitlines()
        )
    }
    return pd.read_csv(verified(folder / name, pins[name]), **kwargs)


def read_framing(folder, split):
    frame = read_public(folder, f"framing-{split}.csv")
    if (
        not frame.question_id.is_unique
        or frame.question_id.isna().any()
        or any(not frame[k].isin(v).all() for k, v in framing.FIELDS.items())
    ):
        raise ValueError("Invalid framing codes")
    return frame[["question_id", *framing.FIELDS]]


def show_labels(rows, metadata, registry):
    show_path = verified(
        ROOT.parent / "configs/appearances.csv",
        "3aa442af04bb733dc2067266c13ecd6c65cf07f1f822d665d8a038a64460bd07",
    )
    legacy = pd.read_csv(show_path).set_index("episode_id", verify_integrity=True).show
    shows = rows.appearance_id.map(legacy)
    from_manifests = []
    for source in registry["sources"]:
        if source["lane"] == "v1" or source["sealed"]:
            continue
        path = metadata / "ingest-v2/freeze-01" / source["file"]
        from_manifests.append(
            pd.read_csv(
                verified(path, source["sha256"]), usecols=["id", "date", "show"]
            )
        )
    canonical = (
        pd.concat(from_manifests).set_index(["id", "date"], verify_integrity=True).show
    )
    lookup = pd.MultiIndex.from_frame(rows[["appearance_id", "date"]])
    shows = shows.fillna(
        pd.Series(canonical.reindex(lookup).to_numpy(), index=rows.index)
    )
    if shows.isna().any() or shows.str.strip().eq("").any():
        raise ValueError("Missing source show for TRAIN appearance")
    return shows.str.strip().str.casefold()


def question_embeddings(rows, packets):
    manifest = json.loads(
        verified(packets / "manifest.json", HASHES["manifest.json"]).read_text()
    )
    # Match saved question packets by the released stance's original turn and question IDs.
    expected = dict(
        zip(
            rows.stance_id.str.rsplit(":s:", n=1).str[0],
            zip(rows.question_id, rows.date, strict=True),
            strict=True,
        )
    )
    by_question = {}
    for batch in manifest["batches"]:
        path = verified(packets / batch["file"], batch["sha256"])
        for key, record in json.loads(path.read_text()).items():
            if key in expected:
                question = record["question_id"]
                text = record["host_question"]
                if (
                    key != record["source_id"]
                    or expected.pop(key) != (question, record["date"])
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    raise ValueError("Changed TRAIN packet turn")
                by_question.setdefault(question, set()).add(text)
    if (
        expected
        or set(by_question) != set(rows.question_id)
        or any(len(texts) != 1 for texts in by_question.values())
    ):
        raise ValueError("Incomplete or conflicting TRAIN question text")
    ids = sorted(by_question)
    texts = [next(iter(by_question[q])) for q in ids]
    vectors = np.vstack([embed(texts[i : i + 32]) for i in range(0, len(texts), 32)])
    if vectors.shape != (len(ids), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid BGE embedding")
    return pd.Series(list(vectors), index=ids)


def fit_weights(rows, origin, *, cap=False, decay=False):
    weights = rows.weight.copy()
    if cap:
        mass = rows.groupby("appearance_id").weight.transform("sum")
        weights *= (CAP / mass).clip(upper=1)
    if decay:
        age = (pd.Timestamp(origin) - pd.to_datetime(rows.date)).dt.days / DAY
        weights *= 2 ** (-age / HALF_LIFE)
    return weights


def calendar_kernel(train, query):
    """Smooth GP with year distance and categorical interactions."""
    gap = np.subtract.outer(query.year.to_numpy(), train.year.to_numpy())
    mismatches = sum(
        np.not_equal.outer(query[k].to_numpy(), train[k].to_numpy()) for k in CATEGORIES
    )
    return 1.5**2 + np.exp(-0.5 * (gap / 4) ** 2 - 0.5 * mismatches), 1.5**2 + 1


def ideal_point_kernel(train, query):
    """One evolving ideal point minus a time-invariant topic difficulty."""
    shared_years = (
        np.minimum.outer(query.year.to_numpy(), train.year.to_numpy())
        - train.year.min()
    )
    same_parent = np.equal.outer(
        query.ref_topic_parent.to_numpy(), train.ref_topic_parent.to_numpy()
    )
    same_leaf = (
        np.equal.outer(query.ref_topic_leaf.to_numpy(), train.ref_topic_leaf.to_numpy())
        & same_parent
    )
    categorical = sum(
        np.equal.outer(query[k].to_numpy(), train[k].to_numpy())
        for k in ["occasion", *framing.FIELDS]
    )
    cov = (
        1.5**2
        + 0.2**2 * shared_years
        + 0.75**2 * same_parent
        + 0.5**2 * same_leaf
        + 0.5**2 * categorical
    )
    diag = (
        1.5**2
        + 0.2**2 * (query.year - train.year.min())
        + 0.75**2
        + 0.5**2
        + 0.5**2 * 4
    )
    return cov, diag.to_numpy()


def logistic_posterior(fit, query, kernel):
    weights = fit.weight.to_numpy()
    cov, _ = kernel(fit, fit)
    _, alpha, system = HierarchicalNegativity._laplace(
        cov, fit.sign.lt(0).to_numpy(dtype=float), weights
    )
    return _predict_logistic(*kernel(fit, query), alpha, system)


def show_forecast(fit, query, framed):
    base = framing.covariance if framed else lambda t, q: _kernel(t, q, walk=False)

    def with_show(train, test):
        k, d = base(train, test)
        same_show = np.equal.outer(test.show.to_numpy(), train.show.to_numpy())
        return k + SHOW_SD**2 * same_show, d + SHOW_SD**2

    def design(rows):
        return framing.design(rows).assign(show=rows.show.to_numpy())

    return logistic_posterior(
        design(fit).assign(weight=fit.weight.to_numpy(), sign=fit.sign.to_numpy()),
        design(query),
        with_show,
    )


def embedding_forecast(fit, query):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        fit[CATEGORIES]
    )

    def design(rows):
        return np.column_stack(
            [enc.transform(rows[CATEGORIES]), np.stack(rows.embedding)]
        )

    model = LogisticRegression(C=1, max_iter=1000)
    model.fit(design(fit), fit.sign.lt(0), sample_weight=fit.weight)
    return model.predict_proba(design(query))[:, 1]


def tabpfn_forecast(fit, query, checkpoint):
    from tabpfn import TabPFNClassifier

    train = fit.drop_duplicates("question_id")
    negative = (
        fit.sign.lt(0)
        .groupby(fit.question_id)
        .mean()
        .reindex(train.question_id)
        .to_numpy()
    )
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan).fit(
        train[CATEGORIES]
    )

    def design(rows):
        return np.column_stack([enc.transform(rows[CATEGORIES]), rows.year])

    train_x, query_x = design(train), design(query)
    # Every context contains one label per question. Average eight stratified
    # draws so questions with several disagreeing labels retain uncertainty.
    rng = np.random.default_rng(0)
    thresholds = (np.arange(8)[:, None] + rng.random((8, len(train)))) / 8
    thresholds = rng.permuted(thresholds, axis=0)
    predictions = []
    for seed, threshold in enumerate(thresholds):
        model = TabPFNClassifier(
            device="cpu",
            model_path=checkpoint,
            n_estimators=4,
            random_state=seed,
            categorical_features_indices=list(range(len(CATEGORIES))),
        )
        model.fit(train_x, (negative > threshold).astype(int))
        predictions.append(model.predict_proba(query_x)[:, 1])
    return np.mean(predictions, axis=0)


def forecast(rows, checkpoint):
    blocks = []
    support = []
    for fold, origin in enumerate(TRAIN_STARTS, 1):
        fit, valid = rows[rows.fold < fold], rows[rows.fold == fold]
        if (
            fit.date.max() >= origin
            or valid.date.min() < origin
            or valid.appearance_id.isin(fit.appearance_id).any()
        ):
            raise ValueError("Expected strictly earlier, disjoint TRAIN appearances")
        query = valid.drop_duplicates("question_id")
        predicted = {
            "Uniform": np.full(len(query), 1 / 3),
            "P3": p3(fit, query),
            "P11": framing.FramedP3(fit).predict(query),
        }
        weights = {
            "Appearance cap": fit_weights(fit, origin, cap=True),
            "Time decay": fit_weights(fit, origin, decay=True),
            "Combined": fit_weights(fit, origin, cap=True, decay=True),
        }
        for name, weight in weights.items():
            weighted = fit.assign(weight=weight)
            if name == "Combined":
                for base, framed in [("P3", False), ("P11", True)]:
                    predicted[f"{base} combined"] = show_forecast(
                        weighted, query, framed
                    )
            else:
                predicted[f"P3 {name.lower()}"] = p3(weighted, query)
                predicted[f"P11 {name.lower()}"] = framing.FramedP3(weighted).predict(
                    query
                )
        for base, framed in [("P3", False), ("P11", True)]:
            predicted[f"{base} show effect"] = show_forecast(fit, query, framed)
        predicted.update(
            {
                "Question embeddings": embedding_forecast(fit, query),
                "Gaussian process": logistic_posterior(fit, query, calendar_kernel),
                "Ideal point": logistic_posterior(fit, query, ideal_point_kernel),
                "TabPFN": tabpfn_forecast(fit, query, checkpoint),
            }
        )
        print("Fold", fold, "complete", flush=True)
        table = pd.DataFrame(predicted, index=query.question_id).reindex(
            valid.question_id
        )
        table.index = valid.index
        blocks.append(
            pd.concat(
                [valid[["fold", "appearance_id", "weight", "sign"]], table], axis=1
            )
        )
        support.append(
            {
                "origin": origin,
                "fit_questions": fit.question_id.nunique(),
                "valid_questions": len(query),
                "valid_appearances": valid.appearance_id.nunique(),
                "seen_show_questions": int(query.show.isin(fit.show).sum()),
                "seen_show_appearances": query.loc[
                    query.show.isin(fit.show), "appearance_id"
                ].nunique(),
                "max_fit_appearance_questions": int(
                    fit.groupby("appearance_id").question_id.nunique().max()
                ),
                "fit_weight": {name: float(w.sum()) for name, w in weights.items()},
            }
        )
    return pd.concat(blocks), list(predicted), support


def metric_draws(rows, p, w):
    if not np.isfinite(p).all() or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid forecast")
    y = rows.sign.lt(0).to_numpy()
    bin_id = np.minimum((p * 10).astype(int), 9)
    bin_residual = (p - y)[:, None] * (bin_id[:, None] == np.arange(10))
    return np.column_stack(
        [w @ loss(rows.sign, p), w @ (p - y) ** 2, np.abs(w @ bin_residual).sum(axis=1)]
    )


def evaluate(rows, models):
    saved = pd.read_csv(
        ROOT / "train/framing/scores.csv", dtype={"fold": str}
    ).set_index(["fold", "path"])
    results = []
    for fold, block in [("pooled", rows), *rows.groupby("fold")]:
        w = (
            np.vstack([np.ones(len(block)), cluster_weights(block.appearance_id)])
            * block.weight.to_numpy()
        )
        w /= w.sum(axis=1, keepdims=True)
        ref = metric_draws(block, block.P3.to_numpy(), w)
        for name in models:
            draws = metric_draws(block, block[name].to_numpy(), w)
            if name in {"Uniform", "P3", "P11"}:
                key = "P0.uniform" if name == "Uniform" else name
                np.testing.assert_allclose(
                    draws[0],
                    saved.loc[(str(fold), key), list(METRICS)].to_numpy(dtype=float),
                    rtol=0,
                    atol=1e-12,
                )
            delta = draws - ref
            low, high = np.quantile(delta[1:], [0.025, 0.975], axis=0)
            result = {"fold": fold, "model": name}
            for i, metric in enumerate(METRICS):
                result.update(
                    {
                        metric: draws[0, i],
                        f"{metric}_delta": delta[0, i],
                        f"{metric}_delta_low": low[i],
                        f"{metric}_delta_high": high[i],
                    }
                )
            results.append(result)
    return pd.DataFrame(results)


def framing_mix(train, sealed):
    out = []
    for field, levels in [*framing.FIELDS.items(), ("joint", None)]:
        if field == "joint":
            a, b = (
                x[list(framing.FIELDS)].astype(str).agg("/".join, axis=1)
                for x in (train, sealed)
            )
            levels = sorted(set(a) | set(b))
        else:
            a, b = train[field], sealed[field]
        for level in levels:
            x, y = int(a.eq(level).sum()), int(b.eq(level).sum())
            out.append(
                {
                    "field": field,
                    "level": level,
                    "train_n": x,
                    "sealed_n": y,
                    "train_share": x / len(a),
                    "sealed_share": y / len(b),
                }
            )
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["public", "packets", "metadata", "out"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = train_rows(args.public).merge(
        read_framing(args.public, "train"), on="question_id", validate="many_to_one"
    )
    if len(rows) != 654:
        raise ValueError("Incomplete registered TRAIN framing")
    registry = json.loads(
        verified(args.packets / "inputs/registry.json", FREEZE_01).read_text()
    )
    if not rows.appearance_id.isin(registry["train"]).all():
        raise ValueError("Outside the frozen TRAIN registry")
    rows = rows.assign(
        show=show_labels(rows, args.metadata, registry),
        year=(pd.to_datetime(rows.date) - pd.Timestamp("2000-01-01")).dt.days / DAY,
    )
    rows["embedding"] = rows.question_id.map(question_embeddings(rows, args.packets))
    with threadpool_limits(1):
        oof, names, support = forecast(rows, tabpfn_checkpoint())
        scores = evaluate(oof, names)
    # Read W_A/W_B membership and host codes after scoring TRAIN. Use no sealed signs.
    train = read_framing(args.public, "train")
    sealed = read_framing(args.public, "sealed")
    sealed_ids = read_public(args.public, "labels-sealed.csv", usecols=["question_id"])
    sealed_eligible = sealed.loc[sealed.question_id.isin(sealed_ids.question_id)]
    if len(sealed_eligible) != sealed_ids.question_id.nunique():
        raise ValueError("Missing framing codes for eligible sealed questions")
    mix = pd.concat(
        [
            framing_mix(train, sealed).assign(cohort="All coded questions"),
            framing_mix(rows.drop_duplicates("question_id"), sealed_eligible).assign(
                cohort="Scoring eligible"
            ),
        ],
        ignore_index=True,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(args.out / "scores.csv", index=False, float_format="%.10f")
    mix.to_csv(args.out / "framing-mix.csv", index=False, float_format="%.10f")
    (args.out / "support.json").write_text(json.dumps(support, indent=2) + "\n")


if __name__ == "__main__":
    main()
