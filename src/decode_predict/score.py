"""M6 question-level evaluation for ordered twin outputs."""

import re

import numpy as np
import pandas as pd

from .ladder import RUNGS

METRICS = ("accuracy", "macro_f1")


def metrics(y, p):
    """One row per resample. Exclude abstention from the set of stance labels."""
    correct = y == p
    total = np.zeros(len(y))
    active = np.zeros(len(y))
    for label in range(-2, 3):
        gold = y == label
        denom = gold.sum(axis=1) + (p == label).sum(axis=1)
        total += 2 * (correct & gold).sum(axis=1) / np.maximum(1, denom)
        active += denom > 0
    return np.column_stack([correct.mean(axis=1), total / active])


def check_candidates(predictions):
    """Reject both legacy IDs and display labels, including k annotations."""
    for name in predictions:
        label = re.sub(r"[-_\s]+", " ", name.strip().casefold())
        base = re.split(r" *\(?k *= *", label, maxsplit=1)[0].strip()
        if base in {
            "llm",
            "llm prior",
            "llm ceiling",
            "leak probe",
            "llmtwin",
            "llm twin",
        }:
            raise ValueError(
                "Historical LLM references are outside the candidate scoreboard"
            )


def scoreboard(questions: pd.DataFrame, predictions: dict, *, seed=0, draws=1000):
    check_candidates(predictions)
    if (
        questions.empty
        or questions.question_id.isna().any()
        or not questions.question_id.is_unique
        or not questions.gold_stance.isin(range(-2, 3)).all()
        or questions.topic.isna().any()
        or any(
            col.isna().any() or not pd.api.types.is_bool_dtype(col)
            for col in [questions.covered]
            + ([questions.leaked] if "leaked" in questions else [])
        )
    ):
        raise ValueError(
            "Expected unique questions, gold stances and boolean covered/leaked flags"
        )
    gold = questions.gold_stance.to_numpy(dtype=int)
    answers = {}
    for name, values in predictions.items():
        if len(values) != len(gold) or any(
            v is not None and v not in range(-2, 3) for v in values
        ):
            raise ValueError(f"Invalid predictions for {name}")
        answers[name] = np.array([3 if v is None else v for v in values])
    reference = "drift" if "drift" in answers else "majority"
    covered = questions.covered
    groups = {
        "all": np.ones(len(gold), bool),
        "covered": covered,
        "uncovered": ~covered,
    }
    if "leaked" in questions:
        groups.update(leaked=questions.leaked, clean=~questions.leaked)
        for a in ("covered", "uncovered"):
            for b in ("leaked", "clean"):
                groups[f"{a}/{b}"] = groups[a] & groups[b]
    groups.update(
        {f"topic/{t}": questions.topic == t for t in sorted(questions.topic.unique())}
    )
    rng = np.random.default_rng(seed)
    rows = []
    for group, mask in groups.items():
        idx = np.flatnonzero(mask)
        n = len(idx)
        sample = rng.choice(idx, (draws, n)) if n else None
        baseline = answers.get(reference)
        if n and baseline is not None:
            base_point = metrics(gold[None, idx], baseline[None, idx])[0]
            base_draws = metrics(gold[sample], baseline[sample])
        for name, p in answers.items():
            row = {
                "twin": name,
                "rung": RUNGS.get(name),
                "reference": reference if baseline is not None else None,
                "group": group,
                "n": n,
                "abstentions": int((p[idx] == 3).sum()),
            }
            if n:
                point = metrics(gold[None, idx], p[None, idx])[0]
                sampled = metrics(gold[sample], p[sample])
                bounds = np.quantile(sampled, [0.025, 0.975], axis=0)
                if baseline is not None:
                    delta = point - base_point
                    delta_bounds = np.quantile(
                        sampled - base_draws, [0.025, 0.975], axis=0
                    )
            for i, key in enumerate(METRICS):
                row[key] = float(point[i]) if n else None
                row[key + "_ci"] = bounds[:, i].tolist() if n else None
                if baseline is not None:
                    row[key + "_delta"] = float(delta[i]) if n else None
                    row[key + "_delta_ci"] = delta_bounds[:, i].tolist() if n else None
            rows.append(row)
    return rows


def negativity_scores(questions, probabilities, *, seed=0, draws=1000):
    """Compare aligned P(negative) forecasts using paired episode resampling."""
    check_candidates(probabilities)
    if (
        questions.empty
        or questions.episode_id.isna().any()
        or not questions.gold_stance.isin(range(-2, 3)).all()
        or "drift" not in probabilities
    ):
        raise ValueError("expected episodes, stances and drift baseline")
    y = (questions.gold_stance.to_numpy() < 0).astype(float)
    episodes, ids = np.unique(questions.episode_id, return_inverse=True)
    weights = np.random.default_rng(seed).multinomial(
        len(episodes), np.full(len(episodes), 1 / len(episodes)), size=draws
    )
    sizes = weights @ np.bincount(ids)
    losses = {}
    for name, values in probabilities.items():
        p = np.asarray(values, dtype=float)
        if p.shape != y.shape or not np.all((0 <= p) & (p <= 1)):
            raise ValueError(f"invalid probabilities for {name}")
        truth = np.where(y == 1, p, 1 - p)
        losses[name] = (-np.log(np.maximum(truth, 1e-15)), (y - p) ** 2)
    baseline = losses["drift"]
    result = {}
    for name, (log_loss, brier) in losses.items():
        diff = log_loss - baseline[0]
        delta = weights @ np.bincount(ids, weights=diff) / sizes
        result[name] = {
            "rung": RUNGS.get(name),
            "log_loss": float(log_loss.mean()),
            "brier": float(brier.mean()),
            "brier_skill": float(1 - brier.sum() / baseline[1].sum())
            if baseline[1].sum()
            else None,
            "log_loss_delta": float(diff.mean()),
            "log_loss_delta_ci": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    return result
