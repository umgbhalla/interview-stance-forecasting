"""Paired comparisons of tabular twins on the same expanding-window predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

from .ladder import RUNGS, label
from .score import check_candidates, metrics
from .tabular import MODELS


def paired_scores(y, answers, *, draws=1000, seed=0):
    """Point estimates and paired percentile intervals relative to fold drift."""
    check_candidates(answers)
    sample = np.random.default_rng(seed).integers(len(y), size=(draws, len(y)))

    def estimates(p):
        return metrics(y[sample], p[sample])

    baseline = answers["drift"]
    reference = estimates(baseline)
    base_point = metrics(y[None], baseline[None])[0]
    rows = []
    for name, p in answers.items():
        point = metrics(y[None], p[None])[0]
        lo, hi = np.quantile(estimates(p) - reference, [0.025, 0.975], axis=0)
        row = {
            "twin": name,
            "rung": RUNGS.get(name),
            "n": len(y),
            "abstentions": int((p == 3).sum()),
        }
        for i, key in [(1, "macro_f1"), (0, "accuracy")]:
            row[key] = point[i]
            row[key + "_delta"] = point[i] - base_point[i]
            row[key + "_low"] = lo[i]
            row[key + "_high"] = hi[i]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable")


def write_comparison(questions, predictions, out: Path):
    """Accept cv.evaluate outputs. Ignore non-tabular twins in combined reports."""
    q = questions.reset_index(drop=True)
    if (
        q.empty
        or q.question_id.isna().any()
        or not q.question_id.is_unique
        or q.topic.isna().any()
        or not q.gold_stance.isin(range(-2, 3)).all()
    ):
        raise ValueError("Expected unique questions with topics and stance labels")
    answers = {}
    for name in (*MODELS, "hybrid-tree", "drift"):
        values = predictions[name]
        if len(values) != len(q) or any(
            v is not None and v not in range(-2, 3) for v in values
        ):
            raise ValueError(f"Invalid predictions for {name}")
        answers[name] = np.array([3 if v is None else v for v in values])
    # Only last-stance abstains, and only when the fit block lacks this topic.
    missing = answers["last-stance"] == 3
    if not np.array_equal(missing, ~q.covered.to_numpy(dtype=bool)) or any(
        (p == 3).any() for name, p in answers.items() if name != "last-stance"
    ):
        raise ValueError("Unexplained tabular abstention or coverage mismatch")
    reasons = q.loc[missing, ["fold", "question_id", "topic"]].assign(
        twin="last-stance", reason="No prior training stance for this topic"
    )
    y = q.gold_stance.to_numpy(dtype=int)
    scores = paired_scores(y, answers)
    correct = pd.DataFrame({name: p == y for name, p in answers.items()})
    topic = correct.groupby(q.topic).mean()
    topic.insert(0, "n", q.topic.value_counts())
    out.mkdir(parents=True, exist_ok=True)
    reasons.to_csv(out / "tabular-abstentions.csv", index=False)
    scores.to_csv(out / "tabular-deltas.csv", index=False)
    topic.to_csv(out / "tabular-topics.csv")
    (out / "tabular.md").write_text(_markdown(scores, topic))
    return scores


def _markdown(scores, topic):
    lines = [
        "# Tabular macro-F1 versus drift",
        "",
        (
            f"{int(topic.n.sum())} validation records across expanding training windows. "
            "Each fold uses its own training drift baseline. Brackets give 95% percentile "
            "intervals for model minus drift from 1,000 paired record resamples "
            "(seed 0). Records from the same episode can be correlated. "
            "Macro-F1 averages over stances present in gold or predictions per draw. "
            "Abstentions count as misses."
        ),
        "",
        "Twin | Macro-F1 | Δ macro-F1 [95% CI] | Accuracy | Δ accuracy [95% CI] | Abstentions",
        "---|---:|---:|---:|---:|---:",
    ]
    for r in scores.itertuples():
        lines.append(
            f"{label(r.twin)} | {r.macro_f1:.4f} | {r.macro_f1_delta:+.4f} "
            f"[{r.macro_f1_low:+.4f}, {r.macro_f1_high:+.4f}] | "
            f"{r.accuracy:.4f} | {r.accuracy_delta:+.4f} "
            f"[{r.accuracy_low:+.4f}, {r.accuracy_high:+.4f}] | {r.abstentions}"
        )
    lines += [
        "",
        "## Accuracy by topic",
        "",
        "Bold cells beat drift on this sample. Small topic counts make these comparisons exploratory.",
        "",
        "Topic | " + " | ".join(map(label, topic.columns)),
        "---|" + "|".join(["---:"] * len(topic.columns)),
    ]
    for name, r in topic.iterrows():
        cells = [f"**{v:.1%}**" if v > r.drift else f"{v:.1%}" for v in r.iloc[1:]]
        lines.append(f"{name} | {int(r.n)} | " + " | ".join(cells))
    return "\n".join(lines) + "\n"


def missing_counts(questions, events):
    """Count records affected by each missing feature, including repeated topics."""
    counts = []
    for fold, rows in questions.groupby("fold"):
        for stage, total in (("fit", int(rows.fit_n.iloc[0])), ("predict", len(rows))):
            n = sum(
                event["missing_inputs"]
                for event in events
                if event["stage"] == stage and event["fold"] == fold
            )
            counts.append(
                {"fold": int(fold), "stage": stage, "inputs": total, "missing_quote": n}
            )
    return counts
