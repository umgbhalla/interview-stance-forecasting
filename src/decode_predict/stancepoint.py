"""R4. Aggregate-only rolling-cutoff evaluation of coded Stance Point positions."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .negativity import HierarchicalNegativity, _predict_logistic

CSV = "stancepoint-positions-2026-Q2.csv"
DIGEST = "b8a430fa1fbbd25c3b5c3c8de20bfcc660bd2e492d1d8dc03c9c9afbc8fb0ef4"
CLASSES = ["oppose", "support", "mixed", "neutral"]
UNIT = ["person", "recording", "item"]
DESIGN = ["person", "item", "year"]


def load(path):
    with ZipFile(path) as archive:
        raw = archive.read(CSV)
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected Kaggle v1 CSV")
    fields = {
        "person_url": "person",
        "question_url": "item",
        "recording_url": "recording",
        "statement_url": "statement",
        "said_on": "date",
        "stance": "stance",
    }
    return pd.read_csv(BytesIO(raw), usecols=list(fields)).rename(columns=fields)


def split(rows):
    x = rows[[*UNIT, "statement", "date", "stance"]].copy()
    if (
        x.isna().any().any()
        or not x.stance.isin(CLASSES).all()
        or x.duplicated(["statement", "item"]).any()
        or x.groupby("statement").recording.nunique().gt(1).any()
    ):
        raise ValueError("Invalid or duplicated statement link")
    x["date"] = pd.to_datetime(x.date, format="%Y-%m-%d", errors="raise")
    x["year"] = x.date.dt.year
    dates = x.groupby("person").date
    # Ranking dates from the end holds ties together. A single day has no past.
    n = dates.transform("nunique")
    test = x[
        n.gt(1) & dates.rank(method="dense", ascending=False).le((n + 4) // 5)
    ].copy()
    if test.empty:
        raise ValueError("No person has a later observation date")
    test["cut"] = test.groupby("person").date.transform("min")
    train = x[n.gt(1) & ~x.recording.isin(test.recording)].copy()
    return train, weighted(test)


def weighted(frame):
    """Divide unit mass over links visible at this cutoff only."""
    return frame.assign(weight=1.0 / frame.groupby(UNIT).date.transform("size"))


def windows(history, held):
    for cut, test in held.groupby("cut"):
        yield weighted(history[history.date < cut]), test


def covariance(a, b, origin):
    """Independent person walks share increments only within a person."""
    person = np.equal.outer(a.person.to_numpy(), b.person.to_numpy())
    item = np.equal.outer(a.item.to_numpy(), b.item.to_numpy())
    elapsed = np.minimum.outer(a.year.to_numpy(), b.year.to_numpy()) - origin
    return 1.5**2 + 0.75**2 * item + person * (0.75**2 + 0.25**2 * elapsed)


def predict(fit, queries):
    """Sequential binary logits with stage-specific weighted sufficient statistics."""
    if (
        fit.empty
        or fit.date.max() >= queries.date.min()
        or fit.recording.isin(queries.recording).any()
    ):
        raise ValueError("Expected earlier history disjoint by recording")
    origin = fit.year.min()
    q = queries[DESIGN]
    diag = 1.5**2 + 2 * 0.75**2 + 0.25**2 * (q.year.to_numpy() - origin)
    remaining = np.ones(len(q))
    probabilities = []
    for i, label in enumerate(CLASSES[:-1]):
        subset = fit[fit.stance.isin(CLASSES[i:])]
        if subset.empty:
            conditional = np.full(len(q), 0.5)
        else:
            cells = (
                subset.assign(hit=subset.weight * subset.stance.eq(label))
                .groupby(DESIGN, as_index=False)[["weight", "hit"]]
                .sum()
            )
            _, alpha, system = HierarchicalNegativity._laplace(
                covariance(cells, cells, origin),
                (cells.hit / cells.weight).to_numpy(),
                cells.weight.to_numpy(),
            )
            conditional = _predict_logistic(
                covariance(q, cells, origin), diag, alpha, system
            )
        probabilities.append(remaining * conditional)
        remaining = remaining * (1 - conditional)
    return np.column_stack([*probabilities, remaining])


def frequencies(fit, test, key):
    counts = fit.groupby([key, "stance"]).weight.sum().unstack(fill_value=0)
    counts = counts.reindex(index=test[key], columns=CLASSES, fill_value=0).to_numpy()
    total = counts.sum(axis=1)
    return (counts + 0.5) / (total[:, None] + 2), (counts[:, 0] + 0.5) / (total + 1)


def losses(fit, test):
    if not test.person.isin(fit.person).all():
        raise ValueError("Missing person history after recording purge")
    model = predict(fit, test[[*DESIGN, "recording", "date"]])
    if not np.isfinite(model).all() or not np.allclose(model.sum(axis=1), 1):
        raise ValueError("Invalid class probabilities")
    truth = pd.Categorical(test.stance, categories=CLASSES).codes
    result = test[["person", "weight"]].copy()
    for name, probs, binary in (
        ("uniform", np.full_like(model, 0.25), np.full(len(test), 0.5)),
        ("prior", *frequencies(fit, test, "person")),
        ("item", *frequencies(fit, test, "item")),  # Post hoc diagnostic only.
        ("p8", model, model[:, 0]),
    ):
        actual = probs[np.arange(len(test)), truth]
        result["four_" + name] = -np.log(actual.clip(1e-15, 1))
        result["binary_" + name] = -np.log(
            np.where(truth == 0, binary, 1 - binary).clip(1e-15, 1)
        )
    return result


def summarize(scores):
    weighted = scores.drop(columns=["person", "weight"]).mul(scores.weight, axis=0)
    sums = weighted.groupby(scores.person).sum()
    mass = scores.groupby("person").weight.sum()
    rng = np.random.default_rng(0)
    draws = rng.integers(len(mass), size=(10000, len(mass)))
    summary = []
    for kind in ["four", "binary"]:
        cols = [kind + "_" + k for k in ["uniform", "prior", "item", "p8"]]
        for average in ["pooled", "equal_person"]:
            values = sums[cols].to_numpy()
            w = mass.to_numpy()
            if average == "equal_person":
                values = values / w[:, None]
                w = np.ones(len(w))
            mean = values.sum(axis=0) / w.sum()
            boot = values[draws].sum(axis=1) / w[draws].sum(axis=1)[:, None]
            row = {
                "target": kind,
                "average": average,
                "uniform": mean[0],
                "prior": mean[1],
                "item_prior": mean[2],
                "p8": mean[3],
            }
            for i, base in enumerate(["uniform", "prior", "item"]):
                delta = boot[:, 3] - boot[:, i]
                row["vs_" + base] = mean[3] - mean[i]
                row[base + "_lo"], row[base + "_hi"] = np.quantile(
                    delta, [0.025, 0.975]
                )
            summary.append(row)
    return pd.DataFrame(summary)


def evaluate(rows):
    history, held = split(rows)
    scores = []
    new_pairs = new_items = 0
    for fit, test in windows(history, held):
        units = test.drop_duplicates(UNIT)
        seen = set(zip(fit.person, fit.item, strict=True))
        new_pairs += sum((r.person, r.item) not in seen for r in units.itertuples())
        new_items += int((~units.item.isin(fit.item)).sum())
        scores.append(losses(fit, test))
    combined = pd.concat(scores, ignore_index=True)
    return summarize(combined), {
        "input_positions": len(rows),
        "input_people": rows.person.nunique(),
        "test_people": held.person.nunique(),
        "cutoffs": held.cut.nunique(),
        "test_positions": len(held),
        "test_recordings": held.recording.nunique(),
        "test_units": len(held.drop_duplicates(UNIT)),
        "test_items": held.item.nunique(),
        "new_pair_units": new_pairs,
        "unseen_item_units": new_items,
    }


if __name__ == "__main__":
    report, counts = evaluate(load(Path("data/raw/r4/input.zip")))
    print(counts)
    print(report.to_csv(index=False, float_format="%.8f"), end="")
