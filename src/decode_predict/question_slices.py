"""B3 TRAIN diagnostics for the identity intervention and new targets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cv import folds
from .host_eval import load_train
from .host_features import FIELDS
from .host_report import retrieval_cv
from .question_controls import checked, inputs, scramble
from .score import cluster_weights
from .transform.pilot import digest
from .transform.tables import embed


def target_slices(rows):
    """A cluster is a connected component of the earlier same-topic cosine graph.
    A query joins an existing component iff it links to an earlier vertex.
    Never connect two validation queries to each other.
    """
    result = {}
    for fit, valid in folds(rows, rows.date, min_train_dates=5):
        if fit.date.max() >= valid.date.min() or set(fit.episode_id) & set(
            valid.episode_id
        ):
            raise ValueError("Crossed episode boundary")
        bank = fit.drop_duplicates("question_id")
        for q in valid.drop_duplicates("question_id").itertuples():
            if q.target_vector is None:
                result[q.question_id] = "unresolved"
                continue
            seen = any(
                v is not None and np.dot(q.target_vector, v) >= 0.80
                for v in bank.loc[bank.topic == q.topic, "target_vector"]
            )
            result[q.question_id] = "seen" if seen else "unseen"
    return result


def pilot_vectors(root, questions, features):
    texts = {
        r.question_id: scramble(r.masked_question, r.question_id)
        for r in questions.itertuples()
    }
    changed = {
        r.question_id
        for r in questions.itertuples()
        if r.masked_question != texts[r.question_id]
    }
    path = Path("runs/pilot")
    draw = json.loads((path / "scrambled-host-draw.json").read_text())
    receipt = json.loads((path / "scrambled-host-1.json").read_text())
    tags = json.loads((root / "pilot/scrambled-host-1.json").read_text())
    if (
        digest(texts) != draw["input_hash"]
        or digest(draw) != receipt["draw_hash"]
        or set(tags) != changed
        or digest(tags) != receipt["results_hash"]
    ):
        raise ValueError("Scrambled pilot mismatch")
    base = features.set_index("question_id")
    updated = base[list(FIELDS)].copy()
    for key, row in tags.items():
        for field, value in checked(row, FIELDS).items():
            updated.at[key, field] = value
    diff = updated.ne(base[list(FIELDS)]).any(axis=1).sum()
    # One active indicator per closed field. Cosine equals fraction of matching tags.
    indicators = pd.get_dummies(updated, columns=list(FIELDS), dtype=float)
    vectors = dict(
        zip(sorted(changed), embed([texts[k] for k in sorted(changed)]), strict=True)
    )
    data = questions[["question_id", "target"]].copy()
    data["q_embedding"] = data.question_id.map(base.q_embedding)
    data["changed"] = data.question_id.isin(changed)
    data["scrambled"] = [
        vectors.get(r.question_id, r.q_embedding) for r in data.itertuples()
    ]
    data["tag_vector"] = data.question_id.map(
        dict(zip(indicators.index, indicators.to_numpy(), strict=True))
    )
    targets = sorted(set(data.target) - {"unspecified"})
    lookup = dict(zip(targets, embed(targets), strict=True))
    data["target_vector"] = [lookup.get(t) for t in data.pop("target")]
    return data, diff


def compare(rows):
    scores, _ = retrieval_cv(rows)
    scores["slice"] = scores.question_id.map(target_slices(rows))
    scores["changed"] = scores.question_id.map(
        rows.set_index("question_id").changed.to_dict()
    )
    for column in ("scrambled", "tag_vector"):
        other, _ = retrieval_cv(rows.assign(q_embedding=rows[column]))
        if not scores.source_id.equals(other.source_id):
            raise ValueError("Mismatched validation samples")
        scores[column] = other.p_neg
    return scores


def estimate(rows, loss):
    if rows.empty:
        return "—"
    w = rows.weight.to_numpy()
    value = np.average(loss, weights=w)
    if rows.episode_id.nunique() < 2:
        return f"{value:.4f} (one episode)"
    draws = cluster_weights(rows.episode_id) * w
    lo, hi = np.quantile((draws @ loss) / draws.sum(axis=1), [0.025, 0.975])
    return f"{value:.4f} [{lo:.4f}, {hi:.4f}]"


def report(subject, output):
    root, tables, questions, features, _, _ = inputs(subject)
    vectors, diff = pilot_vectors(root, questions, features)
    rows = load_train(
        root / "host_inputs.parquet", tables, subject.parent / "audits" / subject.name
    )
    rows = rows.merge(vectors, on="question_id", validate="many_to_one")
    output.mkdir(parents=True, exist_ok=True)
    lines = [
        "# C7 / C9 B3 / C11 · TRAIN only",
        "",
        "Provisional v1 quote signs. Target-specific labels and human audit pending. No held-out estimates.",
        "BGE question kNN (k=5) on earlier episodes. Brier for P(negative), one vote per question, 95% episode bootstrap intervals.",
        "Seen requires a prior same-topic target with cosine ≥0.80. Unspecified targets stay separate.",
        "",
        "| Track | Target | Questions | Episodes | B3 Brier |",
        "|---|---|---:|---:|---|",
    ]
    control = [
        "",
        "## Scrambled names",
        "",
        f"Changed {vectors.changed.sum()} of {len(vectors)} training questions. At least one tag changed on {diff}. Pilot only, source grades pending.",
        "Same folds and k for both encodings. Negative paired delta favors tags and flags the placebo. Small samples cannot establish absence of leakage.",
        "",
        "| Track | Sample | Questions | Episodes | BGE | Tags | Tags minus BGE |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for track, data in [
        ("publisher", rows.loc[rows.attribution_method == "publisher_label"]),
        ("inclusive", rows),
    ]:
        scores = compare(data.reset_index(drop=True))
        scores.to_csv(output / f"{track}.csv", index=False)
        for key in ("seen", "unseen", "unresolved"):
            g = scores.loc[scores.slice == key]
            brier = estimate(g, (g.p_neg - g.sign.lt(0).astype(float)) ** 2)
            lines.append(
                f"| {track} | {key} | {g.question_id.nunique()} | {g.episode_id.nunique()} | {brier} |"
            )
        for key, g in [("changed", scores.loc[scores.changed]), ("all", scores)]:
            y = g.sign.lt(0).astype(float)
            a = (g.scrambled - y) ** 2
            b = (g.tag_vector - y) ** 2
            control.append(
                f"| {track} | {key} | {g.question_id.nunique()} | {g.episode_id.nunique()} | {estimate(g, a)} | {estimate(g, b)} | {estimate(g, b - a)} |"
            )
    (output / "README.md").write_text("\n".join(lines + control) + "\n")


if __name__ == "__main__":
    import sys

    report(Path(sys.argv[1]), Path(sys.argv[2]))
