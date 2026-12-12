"""Offline, train-only C9 report on screened host questions."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .host_evidence import audit_links
from .host_features import (
    FIELDS,
    KNN_COLUMNS,
    PROMPT,
    check_columns,
    knn_negativity,
    screened_inputs,
)
from .ladder import RUNGS
from .transform.model import BULK, request_key

REFERENCE = """## C10 · Historical references only

| Reference | Earlier five-class publisher macro-F1 | Earlier five-class inclusive macro-F1 |
|---|---:|---:|
| LLM ceiling (k=5) | 0.2179 | 0.1927 |
| Leak probe (k=0) | 0.2210 | 0.2288 |
| hybrid-tree | 0.2211 | 0.1891 |

These archived results from split 4530 used a different target set and different windows.
They are not comparable to the host-question results. No reference was rerun, used as a feature or ranked.
See docs/llm_twin.md for provenance.
"""


def check_host_file(subject):
    cfg = yaml.safe_load(subject.read_text())
    pin = yaml.safe_load((subject.parent / "hosts" / subject.name).read_text())[
        "host_inputs_sha256"
    ]
    source = Path("data/raw") / cfg["subject"] / "host_inputs.parquet"
    if sha256(source.read_bytes()).hexdigest() != pin:
        raise ValueError("Host inputs differ from reviewed masked questions")
    return cfg


def features_for(questions, path):
    """Check the feature artifact before labels are joined."""
    features = pd.read_parquet(path)
    check_columns(features, {"question_id", *FIELDS, "q_length", "q_embedding"})
    if not features.question_id.is_unique or set(features.question_id) != set(
        questions.question_id
    ):
        raise ValueError("Feature IDs disagree with screened host questions")
    lengths = questions.set_index("question_id").masked_question.str.split().str.len()
    if (
        features.isna().any().any()
        or not features.q_length.eq(features.question_id.map(lengths)).all()
        or (features.q_length < 1).any()
    ):
        raise ValueError("Incomplete host features")
    for key, schema in FIELDS.items():
        if "enum" in schema and not features[key].isin(schema["enum"]).all():
            raise ValueError("Unknown host category")
    if not pd.api.types.is_bool_dtype(features.q_controversy):
        raise ValueError("Expected boolean controversy")
    receipts = pd.read_csv(path.with_name("host_feature_receipts.csv")).set_index(
        "question_id", verify_integrity=True
    )
    expected = questions.set_index("question_id").masked_question.map(
        lambda text: request_key(BULK, PROMPT + json.dumps(text), FIELDS)
    )
    if not expected.sort_index().equals(receipts.request_key.sort_index()):
        raise ValueError("Feature receipts differ from masked question prompts")
    return features


def display(score):
    return "—" if pd.isna(score) else f"{score:.3f}"


def host_rungs(predictions):
    # Selection is a policy. Report its actual underlying model in each fold.
    choices = predictions.loc[predictions.model == "selected", "choice"].astype(str)
    selected = {RUNGS["drift"] if c == "drift" else "Primary" for c in choices}
    return {
        **RUNGS,
        "hierarchical": "B6 prototype",
        "selected": "/".join(sorted(selected)),
    }


def summary(track, predictions, scores, loo):
    drift = predictions[predictions.model == "drift"]
    rungs = host_rungs(predictions)
    count = drift.question_id.nunique()
    episodes = drift.episode_id.nunique()
    title = (
        "Publisher labels · primary"
        if track == "publisher"
        else "With caption excerpts · sensitivity"
    )
    counts = (
        drift.groupby("sign").weight.sum().reindex([-1, 0, 1], fill_value=0) / count
    )
    choices = (
        predictions[predictions.model == "selected"].groupby("fold").choice.first()
    )
    policy = ", ".join(f"fold {fold} {choice}" for fold, choice in choices.items())
    call_counts = (
        predictions.drop_duplicates(["model", "question_id"])
        .groupby(["model", "pred_sign"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[-1, 0, 1, 3], fill_value=0)
    )
    calls = "\n".join(
        f"| {rungs[name]} · {name} | " + " | ".join(map(str, values)) + " |"
        for name, values in call_counts.iterrows()
    )
    lines = [
        f"## {title}",
        "",
        f"{count} validation questions across {episodes} episodes yielded {len(drift)} stance labels.",
        "",
        f"Question-weighted shares were {counts[-1]:.1%} negative, {counts[0]:.1%} balanced and {counts[1]:.1%} positive.",
        f"Inner selection chose {policy}.",
        "",
        "| Model | P(negative) log loss | Δ vs drift [95% CI] | Brier | Brier skill | Sign macro-F1 | Balanced accuracy | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    secondary = [
        "| Model | Five-class macro-F1 | Quadratic weighted κ | MAE |",
        "|---|---:|---:|---:|",
    ]
    for model, group in scores.groupby("model", sort=False):
        stats = group.set_index("metric", verify_integrity=True)
        loss = stats.loc["log_loss"]
        delta = f"{loss.delta:+.3f} [{loss.low:+.3f}, {loss.high:+.3f}]"
        values = [
            display(stats.at[k, "score"])
            for k in (
                "brier",
                "brier_skill",
                "sign_macro_f1",
                "balanced_accuracy",
                "coverage",
            )
        ]
        lines.append(
            f"| {rungs[model]} · {model} | {loss.score:.3f} | {delta} | "
            + " | ".join(values)
            + " |"
        )
        values = [
            display(stats.at[k, "score"]) for k in ("five_macro_f1", "qwk", "mae")
        ]
        secondary.append(f"| {rungs[model]} · {model} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "### Decisions per distinct question",
            "",
            "| Model | Negative | Balanced | Positive | Abstained |",
            "|---|---:|---:|---:|---:|",
            calls,
            "",
            f"[Matched 80% coverage]({track}/matched-coverage.csv) is descriptive only. Outer confidence ranks do not determine fitted cutoffs.",
            "",
            "### Episode sensitivity",
            "",
        ]
    )
    for model, g in loo[loo.metric == "log_loss"].groupby("model"):
        if model != "drift":
            lines.append(
                f"- {rungs[model]} · {model} minus B6 drift ranged from {g.delta.min():+.3f} to {g.delta.max():+.3f} after omitting one validation episode at a time."
            )
    lines.extend(
        [
            "",
            "### Secondary five-class results",
            "",
            *secondary,
            "",
            f"[All metrics and paired intervals]({track}/scores.csv) · [Omitted episodes]({track}/loo.csv) · [Fold selection]({track}/selection.csv) · [Predictions]({track}/predictions.csv) · [Earlier neighbours]({track}/neighbors.csv)",
        ]
    )
    return "\n".join(lines)


def trace_neighbors(fit, queries):
    """Independently audit the fitted kNN feature against a direct cosine sort."""
    expected = knn_negativity(fit[[*KNN_COLUMNS, "sign"]], queries)
    bank = fit.sort_values("question_id").drop_duplicates("question_id")
    if not bank.date.max() < queries.date.min() or set(bank.episode_id) & set(
        queries.episode_id
    ):
        raise ValueError("Invalid retrieval cutoff")
    fractions = fit.sign.lt(0).groupby(fit.question_id).mean()
    x = np.stack(bank.q_embedding).astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    links = []
    for q, rate in zip(queries.itertuples(), expected, strict=True):
        v = np.asarray(q.q_embedding, dtype=float)
        scores = x @ (v / np.linalg.norm(v))
        top = np.argsort(-scores, kind="stable")[:5]
        nearest = bank.iloc[top]
        if not np.isclose(fractions.loc[nearest.question_id].mean(), rate):
            raise ValueError("Neighbor audit disagrees with fitted feature")
        for rank, (j, n) in enumerate(zip(top, nearest.itertuples(), strict=True), 1):
            links.append(
                {
                    "question_id": q.question_id,
                    "date": q.date,
                    "episode_id": q.episode_id,
                    "rank": rank,
                    "neighbor": n.question_id,
                    "neighbor_date": n.date,
                    "neighbor_episode": n.episode_id,
                    "cosine": scores[j],
                    "negative_fraction": fractions[n.question_id],
                    "knn_negativity": rate,
                }
            )
    return links


def retrieval_cv(rows):
    """B3 diagnostic. One unit of mass per distinct prior question."""
    from .cv import folds

    trace = []
    parts = []
    for i, (fit, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        queries = valid.drop_duplicates("question_id")[KNN_COLUMNS]
        links = trace_neighbors(fit, queries)
        trace.extend({**r, "fold": i, "fit_end": fit.date.max()} for r in links)
        rates = pd.crosstab(fit.question_id, fit.stance, normalize="index").reindex(
            columns=range(-2, 3), fill_value=0
        )
        neighbors = pd.DataFrame(links)
        counts = (
            rates.loc[neighbors.neighbor]
            .groupby(neighbors.question_id.to_numpy())
            .sum()
        )
        counts = counts.reindex(queries.question_id, fill_value=0)
        votes = counts.to_numpy() + [0.25, 0.25, 0.5, 0.25, 0.25]
        five = votes / votes.sum(axis=1, keepdims=True)
        sign = np.column_stack(
            [five[:, :2].sum(axis=1), five[:, 2], five[:, 3:].sum(axis=1)]
        )
        pred = queries[["question_id"]].assign(
            model="content",
            fold=i,
            p_neg=sign[:, 0],
            p_zero=sign[:, 1],
            p_pos=sign[:, 2],
            pred_sign=sign.argmax(axis=1) - 1,
            pred_stance=five.argmax(axis=1) - 2,
            threshold=np.nan,
            tau=0.0,
        )
        labels = valid[
            [
                "source_id",
                "episode_id",
                "question_id",
                "date",
                "sign",
                "stance",
                "weight",
            ]
        ]
        parts.append(labels.merge(pred, on="question_id", validate="many_to_one"))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(trace)


def write_track(rows, output, *, checkpoint, subject="ben-affleck", priors=None):
    from .floor import floor_cv
    from .hierarchical_cv import hierarchical_cv
    from .host_eval import evaluate_predictions
    from .host_ladder import ladder_cv
    from .primary import coverage_matched, nested_cv

    predictions, selection = nested_cv(rows)

    content, links = retrieval_cv(rows)
    hierarchy = hierarchical_cv(rows)

    def drift(frame):
        return (
            frame.loc[frame.model == "drift"]
            .set_index("source_id", verify_integrity=True)
            .sort_index()[["fold", "p_neg", "p_zero", "p_pos"]]
        )

    pd.testing.assert_frame_equal(
        drift(predictions), drift(hierarchy), check_dtype=False, atol=1e-10, rtol=1e-10
    )
    cutoffs = predictions.groupby("fold").fit_end.first()
    predictions = pd.concat(
        [predictions, content, hierarchy.loc[hierarchy.model == "hierarchical"]],
        ignore_index=True,
    )
    predictions["fit_end"] = predictions.fit_end.fillna(predictions.fold.map(cutoffs))
    floor = floor_cv(rows, subject=subject, priors=priors)
    external = floor[floor.model.isin(["camp-line", "population"])].copy()
    base = floor[floor.model.isin(["chance", "train-prior"])].copy()
    base["pred_stance"] = base.pred_stance.astype(int)
    predictions = pd.concat(
        [predictions, ladder_cv(rows, checkpoint), base], ignore_index=True
    )
    if set(links.question_id) != set(predictions.question_id):
        raise ValueError("Validation questions differ from neighbor trace")
    if (
        predictions.groupby(["model", "question_id"])[
            ["fold", "p_neg", "p_zero", "p_pos", "pred_sign", "pred_stance"]
        ]
        .nunique(dropna=False)
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Each question must receive one forecast per model")
    if not predictions.pred_sign.eq(3).equals(
        predictions.abstention_reason.fillna("").ne("")
    ):
        raise ValueError("Missing or inconsistent abstention reason")
    ordered = predictions.sort_values("model", kind="stable").reset_index(drop=True)
    matched_rows = coverage_matched(ordered)
    # B3 and hierarchical sign and ordinal modes can differ.
    always = matched_rows.model.isin(
        ["content", "hierarchical"]
    ) & matched_rows.pred_sign.ne(3)
    matched_rows.loc[always, "pred_sign"] = ordered.loc[always, "pred_sign"]
    matched, _ = evaluate_predictions(matched_rows)
    report = write_results(rows, output, predictions, selection, links, matched)
    return report + "\n\n" + external_summary(external, output)


def external_summary(external, output):
    """Keep unsupported forecasts out of paired comparisons and confidence ranks."""
    lines = [
        "### External floors · covered questions only",
        "",
        "| Model | Covered | Coverage | P(negative) log loss | Brier | Sign accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in external.groupby("model"):
        rung = RUNGS[name]
        group.assign(rung=rung).to_csv(output / f"{name}.csv", index=False)
        covered = group[group.pred_sign != 3]
        n, total = covered.question_id.nunique(), group.question_id.nunique()
        metrics = "— | — | —"
        if n:
            y = covered.sign < 0
            p = covered.p_neg
            losses = [
                -np.log(np.maximum(np.where(y, p, 1 - p), 1e-15)),
                (p - y) ** 2,
                covered.sign.eq(covered.pred_sign),
            ]
            metrics = " | ".join(
                f"{np.average(v, weights=covered.weight):.3f}" for v in losses
            )
        lines.append(
            f"| [{rung} · {name}]({output.name}/{name}.csv) | {n}/{total} | {n / total:.1%} | {metrics} |"
        )
    if "population" not in set(external.model):
        lines.append(
            "| B0 · population (no linked distributions) | — | — | — | — | — |"
        )
    lines.extend(
        [
            "",
            "Missing positions are abstentions. Covered-only scores cannot establish the full B1–B3 comparison.",
        ]
    )
    return "\n".join(lines)


def write_results(rows, output, predictions, selection, links, matched):
    """Render paired forecasts without rerunning prediction or selection."""
    from .host_eval import evaluate_predictions
    from .risk import write_risk_report

    scores, loo = evaluate_predictions(predictions)
    evidence = audit_links(rows, links, predictions)
    rungs = host_rungs(predictions)
    for frame in (predictions, matched, scores, loo):
        frame["rung"] = frame.model.map(rungs)
    predictions.loc[predictions.model == "selected", "rung"] = predictions.loc[
        predictions.model == "selected", "choice"
    ].map(lambda c: RUNGS["drift"] if c == "drift" else "Primary")
    selection["rung"] = selection.candidate.map(
        lambda c: RUNGS["drift"] if c == "drift" else "Primary"
    )
    output.mkdir(parents=True, exist_ok=True)
    selection = selection[["fold", "fit_end", "candidate", "selected", "rung"]]
    paths = predictions.loc[
        predictions.rung == "B4", ["model", "fold", "question_id", "rule_path"]
    ].drop_duplicates()
    if (
        paths.rule_path.isna().any()
        or len(paths) != 4 * predictions.question_id.nunique()
    ):
        raise ValueError("Incomplete B4 paths")
    paths.to_csv(output / "rule-paths.csv", index=False)
    (output / "rule-paths.txt").write_text(
        "".join(
            f"{r.model} fold {r.fold} {r.question_id}  {r.rule_path}\n"
            for r in paths.itertuples()
        )
    )
    for name, frame in [
        ("predictions", predictions),
        ("selection", selection),
        ("neighbors", links),
        ("evidence", evidence),
        ("scores", scores),
        ("matched-coverage", matched),
        ("loo", loo),
    ]:
        frame.to_csv(output / f"{name}.csv", index=False)
    risk = write_risk_report(predictions, output)
    # Keep the registered risk module and numeric model keys unchanged.
    for model, rung in rungs.items():
        risk = risk.replace(f"\n{model} |", f"\n{rung} · {model} |")
    return (
        summary(output.name, predictions, scores, loo)
        + "\n\n"
        + risk
        + f"""

[B4 rule paths for each prediction]({output.name}/rule-paths.txt)

### C11 · B3 evidence checks

All {len(evidence)} cited questions matched earlier training records and reproduced the stored probabilities.
Removing one cited question and retrieving the next available neighbour changed P(negative) in {evidence.changed.sum()} of {len(evidence)} checks.
This measures reliance on the retrieved records. It cannot establish the truth of a statement or independent corroboration.
[Inspect source IDs and removal results]({output.name}/evidence.csv)"""
    )


def build_report(subject, output, *, checkpoint):
    from .host_eval import load_train

    cfg = check_host_file(subject)
    root = Path("data/raw") / cfg["subject"]
    tables = Path("data/derived") / cfg["subject"]
    questions = screened_inputs(cfg, root, tables)
    path = tables / "host_features.parquet"
    features = features_for(questions, path)
    rows = load_train(
        root / "host_inputs.parquet", tables, subject.parent / "audits" / subject.name
    )
    if set(rows.question_id) != set(features.question_id):
        raise ValueError("Evaluation scope differs from feature scope")
    rows = rows.merge(features, on="question_id", validate="many_to_one")
    sections = [
        write_track(
            rows.loc[rows.attribution_method == "publisher_label"].reset_index(
                drop=True
            ),
            output / "publisher",
            checkpoint=checkpoint,
            subject=cfg["subject"],
        ),
        write_track(
            rows, output / "inclusive", checkpoint=checkpoint, subject=cfg["subject"]
        ),
    ]
    write_overview(output, cfg, features, path, sections)


def write_overview(output, cfg, features, path, sections):
    references = REFERENCE if cfg["subject"] == "ben-affleck" else ""
    pilot = (
        "The first Ben Affleck label pilot (board #4736) reported 24 correct signs and 21 correct five-class stances out of 30. This pilot does not establish accuracy on the screened questions."
        if references
        else ""
    )
    (output / "README.md").write_text(f"""# {cfg["name"]} · host-question forecasts

**Train only.** The human audit and source permissions are pending. These are provisional comparisons against extracted labels.
No held-out episode was scored. Each question contributes one unit of weight divided among its labels.
{pilot}
The tracks have different validation questions and dates. Their difference cannot isolate a caption effect.

## C9 · Baseline ladder

| Rung | Host-question coverage |
|---|---|
| B0 | Uniform sign and training-prefix sign prior. Population requires an exact survey link |
| B1 | Last topic sign and long-run sign mean |
| B2 | Declared camp platform on explicitly matched policy propositions |
| B3 | Nearest earlier host questions |
| B4 | FFT, CORELS, GOSDT and RuleFit with decision paths |
| B5 | Random forest, gradient boosting and TabPFN |
| B6 | DriftTwin and the single-person hierarchical prototype |

The B1–B3 floor is unverified without B2. Primary comparisons are L2 logistic regression and ridge on own history.
Selected rows identify the underlying rung chosen by the nested procedure.
## C7 · Evaluation scope

These are forward training windows only. They do not implement the full F2 gap protocol.
No held-out F1 within-period, F2 forward, F3 unseen-topic or F4 contamination-flagged scores are available.
Neither name-only nor completion controls ran here. The C4 gold-set precision and recall thresholds remain unverified.
Source reliability and time-indexed corroboration have not been estimated. Prediction scores cannot certify evidence quality.

## C11 · Primary outcomes from outer episode CV

Lower log loss for P(negative) is better. Positive Brier skill means lower squared error than drift.
Sign macro-F1 uses negative, balanced and positive. Abstentions count as errors.
The selected policy compares logistic models to B6 drift in earlier episodes, preferring drift within one cluster standard error. The sign decision aims for 80% coverage on inner folds. Code 3 in pred_sign marks abstention. B3 content and the single-person B6 hierarchical prototype are separate diagnostics.
B3 and the hierarchical model always predict. B3 adds half a vote per sign to five nearest-question votes and splits that prior equally across the two nonzero magnitudes on each side.
These scores estimate the procedure across outer training prefixes. Each paired interval uses 1,000 resamples of whole validation episodes with seed 0. Overlapping fit windows can still narrow intervals. The delete-one check keeps fitted predictions fixed.

{sections[0]}

{sections[1]}

## C5 · Host feature provenance

Only the masked host turn reaches Haiku and BGE. The question tags cover target type, public relationship, framing, controversy and format.
Across {len(features)} screened training questions, {features.q_format.eq("unknown").sum()} have unknown format and {features.q_relationship.eq("unknown").sum()} have unknown relationship.
These question-situation tags are experimental and have no separate human validation yet.
The nearest-neighbour feature uses the negative fraction for each distinct earlier training question. Ties are resolved by question ID. No same-day or same-episode labels qualify.

Frozen split SHA-256 `{cfg["split_sha256"]}`

Host features SHA-256 `{sha256(path.read_bytes()).hexdigest()}`

{references}""")
    print((output / "README.md").resolve())
