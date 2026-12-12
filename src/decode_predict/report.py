"""Synthetic M6 demo and real train-only CV reports."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .content import ContentTwin
from .score import METRICS, scoreboard
from .tabular import TabularTwin


def charts(rows, calibration, output):
    table = pd.DataFrame(rows).set_index(["group", "twin"])
    names = table.loc["all"].index
    for file, groups, keys in [
        ("twins", ["all", "all"], METRICS),
        ("coverage", ["covered", "uncovered"], ["accuracy"] * 2),
    ]:
        fig = Figure(figsize=(10, max(4, len(names) * 0.38)), layout="constrained")
        for ax, group, key in zip(fig.subplots(1, 2), groups, keys, strict=True):
            data = table.loc[group]
            ax.set_title(
                f"{group.title()} · {key.replace('_', ' ')}  (n={data.n.iloc[0]})"
            )
            ax.set_xlim(0, 1.04)
            if data.n.iloc[0]:
                ax.barh(
                    names,
                    data[key],
                    color="#288780" if group != "uncovered" else "#cf763f",
                )
                for name, ci in data[key + "_ci"].items():
                    ax.plot(ci, [name, name], "|-", color="#152944", clip_on=False)
            else:
                ax.text(0.5, 0.5, "No questions", ha="center")
        fig.savefig(output / f"{file}.png", dpi=150)
    if calibration is None:
        return
    topics = [g for g in table.index.unique(0) if g.startswith("topic/")]
    fig = Figure(figsize=(11, max(4, len(topics) * 0.4)), layout="constrained")
    for ax, key in zip(fig.subplots(1, 2), METRICS, strict=True):
        values = np.array([table.loc[t, key].values for t in topics])
        ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_yticks(range(len(topics)), [t[6:] for t in topics])
        ax.set_title(key.replace("_", " ").title())
        for (y, x), v in np.ndenumerate(values):
            ax.text(
                x,
                y,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v > 0.55 else "#142840",
            )
    fig.savefig(output / "topics.png", dpi=150)

    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="#9faebb")
    for confidence, group in calibration.groupby("confidence"):
        rate = group.correct.mean()
        ax.scatter(confidence, rate, s=80, color="#288780")
        ax.annotate(
            f"n={len(group)}",
            (confidence, rate),
            xytext=(6, 4),
            textcoords="offset points",
        )
    ax.set(
        title="Content · before abstention",
        xlabel="Training estimate of correctness",
        ylabel="Observed accuracy",
        xlim=(-0.05, 1.05),
        ylim=(-0.05, 1.08),
    )
    fig.savefig(output / "calibration.png", dpi=150)


def demo(output: Path):
    root = Path("data/fixtures")
    train = pd.read_parquet(root / "t1.parquet")
    t4 = pd.read_parquet(root / "t4.parquet")
    q = pd.read_parquet(root / "questions.parquet")
    # Exercise all score groups without changing the shared four-row fixture.
    rng = np.random.default_rng(0)
    q = pd.concat(
        [q]
        + [
            q.assign(
                question_id=q.question_id + f"-{month}",
                date=f"2021-{month:02d}-01",
                gold_stance=rng.integers(-2, 3, size=len(q)),
            )
            for month in range(2, 11)
        ],
        ignore_index=True,
    )
    # Fixed guesses independent of the evaluation labels, for exercising the splits.
    probe = {"books": 2, "music": 0, "games": 1, "gardening": -1}
    q["leaked"] = q.topic.map(probe) == q.gold_stance
    inputs = q[["topic", "date", "question_id"]]
    model = ContentTwin()
    model.fit(t4.merge(train[["source_id", "stance"]], validate="one_to_one"))
    links = model.link(inputs)
    predictions = {model.name: links.prediction.tolist()}
    for name in ("last-stance", "majority", "tree", "random-forest"):
        twin = TabularTwin(name)
        twin.fit(train)
        predictions[name] = twin.predict(inputs)
    rows = scoreboard(q, predictions)

    # Laplace smoothing keeps empty train bins at 0.5.
    def bucket(values):
        return np.minimum(9, np.floor(values.clip(0, 1).astype(float) * 10))

    history = model.history
    counts = history.groupby(bucket(history.cosine)).correct.agg(["sum", "size"])
    rate = (counts["sum"] + 1) / (counts["size"] + 2)
    links["confidence"] = bucket(links.cosine).map(rate).fillna(0.5)
    links["correct"] = links.nearest_source_id.map(model.answers) == q.gold_stance
    output.mkdir(parents=True, exist_ok=True)
    links.assign(question_id=q.question_id).to_csv(output / "links.csv", index=False)
    pd.DataFrame(predictions).join(q).to_csv(output / "predictions.csv", index=False)
    charts(rows, links, output)
    (output / "scorecard.json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "threshold": model.threshold,
                "seed": 0,
                "draws": 1000,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    (output / "scorecard.md").write_text(
        "# Synthetic scorecard\n\n" + markdown(rows) + "\n"
    )
    (output / "README.md").write_text(f"""# Synthetic stance prediction · M6

**Pipeline test only.** {len(q)} invented questions cannot establish model quality.
Reproduce from the repository root with `uv run --locked dp fixtures --seed 0`
and `uv run --locked dp report`. The first run needs the pinned public BGE assets.

![Accuracy and macro-F1 with 95% intervals](twins.png)

## How the inputs become predictions

1. **Ingest.** The fixture replaces dated public interviews with {len(train)} invented answers.
   A real run keeps attributed turns local and records source dates in the manifest.
2. **Freeze.** All fixture answers precede the questions. Real runs freeze the oldest
   80% of episodes for training and publish the split hash before extraction.
3. **Transform.** Synthetic T1 provides topic, stance (−2 to +2), hedge and evidence.
   T2 summarizes topic history. T3 contains two axis placements. T4 holds canonical
   questions. Real extraction masks names and validates exact quote spans.
   Real evaluation waits for Umang's approval of at least 45 of 50 checked records.
4. **Build questions and fit.** Coverage means a topic occurs in training. The demo
   retains the four original questions and appends nine monthly rounds with
   uniformly sampled stances (NumPy seed 0) to exercise the graphs. It
   uses “What about [topic]?” and fixed mock probe guesses (books +2, music 0,
   games +1, gardening −1). A match with gold marks a leak for this diagnostic only.
   No gold or probe flags enter the twins. Last stance abstains on new topics.
   Majority uses the training mode. A depth-3 tree and seeded forest learn from
   prior-only T2 features. Content recomputes BGE-small-en-v1.5 CLS vectors and
   searches all training answers by exact cosine. Ties use the first row.
   On {len(history)} strictly earlier-date training links, the cutoff **{model.threshold:.7f}**
   maximized macro-F1, then accuracy, then cutoff (cosines rounded to seven decimals).
   Lower scores abstain. Inspect [links](links.csv) and [outputs](predictions.csv).
5. **Hybrid comparison.** M5 quote and axis features, dynamic inference and LLM
   comparisons are outside this fixture run. No real subject or probe was scored.
6. **Score.** Abstentions count as misses and as false negatives for the true class.
   Macro-F1 averages over stances present in gold or predictions in each sample.
   Both metrics use 1,000 paired question resamples within each group (seed 0),
   with percentile bounds at 2.5% and 97.5%. Empty groups have no estimate.
   Singleton intervals collapse. Questions from one episode may be correlated.

## Coverage and topic breakdown

![Accuracy by coverage](coverage.png)

![Per-topic accuracy and macro-F1](topics.png)

## Calibration

Before abstention, group nearest links by cosine in tenths (negative values in
the first bin, 1 in the last). Confidence is (training hits + 1) / (training
links + 2) in that bin. Empty bins give 0.5. Dots group identical estimates.
The diagonal represents perfect calibration.

![Content reliability](calibration.png)

[Full scorecard including leaked and clean groups](scorecard.md) · [JSON](scorecard.json)
""")


def markdown(rows):
    def display(r, k):
        if not r["n"]:
            return "—"
        lo, hi = r[k + "_ci"]
        return f"{r[k]:.2f} [{lo:.2f}, {hi:.2f}]"

    lines = [
        "| Group | Twin | N | Abstained | Accuracy [95% CI] | Macro-F1 [95% CI] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['group']} | {r['twin']} | {r['n']} | {r['abstentions']} | {display(r, 'accuracy')} | {display(r, 'macro_f1')} |"
        )
    return "\n".join(lines)


def quality(cfg, train, t1, audit, failures, q):
    from collections import Counter

    from .transform.model import BULK

    paired = audit[(audit.model == BULK) & audit.sonnet_stance.notna()]
    same_topic = paired.topic == paired.sonnet_topic
    same_stance = paired.stance == paired.sonnet_stance
    topics = t1.topic.value_counts().reindex([*cfg["topics"], "other"], fill_value=0)
    return {
        "episodes": len(train),
        "episodes_with_records": t1.episode_id.nunique(),
        "records": len(t1),
        "attribution_episodes": dict(Counter(r["source"] for r in train)),
        "topics": topics.to_dict(),
        "other_share": float(topics["other"] / len(t1)),
        "audit": len(audit),
        "paired": len(paired),
        "topic_agreement": int(same_topic.sum()),
        "stance_agreement": int(same_stance.sum()),
        "joint_agreement": int((same_topic & same_stance).sum()),
        "span_failures": len(failures),
        "failures_by_model": dict(Counter(model for _, model in failures)),
        "haiku_hits": int(q.haiku_hit.sum()),
        "sonnet_hits": int(q.sonnet_hit.sum()),
        "either_hits": int(q.leaked.sum()),
    }


def train_report(cfg, root, out, split, manifest, failures, output):
    from .cv import evaluate

    def read(table):
        return pd.read_parquet(out / f"{table}.parquet")

    t1 = read("t1")
    q, answers = evaluate(
        manifest, split, t1, read("t3"), read("t4"), read("probe"), cfg
    )
    rows = scoreboard(q, answers)
    train = [r for r in manifest if r["id"] in split["train"]]
    d = quality(cfg, train, t1, pd.read_csv(root / "audit.csv"), failures, q)
    output.mkdir(parents=True, exist_ok=True)
    charts(rows, None, output)
    q.join(pd.DataFrame(answers)).to_csv(output / "predictions.csv", index=False)
    card = {
        "subject": cfg["subject"],
        "split_sha256": cfg["split_sha256"],
        "evaluation": "train_cv",
        "seed": 0,
        "draws": 1000,
        "quality": d,
        "rows": rows,
    }
    (output / "scorecard.json").write_text(
        json.dumps(card, indent=2, allow_nan=False) + "\n"
    )
    (output / "scorecard.md").write_text(
        "# Train CV scorecard\n\n" + markdown(rows) + "\n"
    )
    topics = "\n".join(
        f"| {t} | {count} | {count / len(t1):.1%} |" for t, count in d["topics"].items()
    )
    mix = ", ".join(
        f"{n} {method.replace('_', ' ')}"
        for method, n in d["attribution_episodes"].items()
    )
    windows = "\n".join(
        f"| {i} | {g.fit_end.iloc[0]} | {g.fit_n.iloc[0]} | {g.date.min()} | {g.date.max()} | {len(g)} |"
        for i, g in q.groupby("fold")
    )
    (output / "README.md").write_text(f"""# {cfg["name"]} · train-only cross-validation

**Provisional.** The 50-record hand check is pending. No held-out answers were used.
The targets are extracted opinions. These scores measure agreement with machine labels.

{markdown([r for r in rows if r["group"] == "all"])}

![Train CV](twins.png)

[Coverage chart](coverage.png) · [Full breakdown](scorecard.md) · [JSON](scorecard.json) · [Fold predictions](predictions.csv)

## Data quality

- Attribution across {len(train)} train episodes included {mix}. Caption attribution has no independent speaker check.
- {d["episodes_with_records"]} episodes yielded {len(t1)} records. The other bucket contains {d["topics"]["other"]} ({d["other_share"]:.1%}). Its records can refer to different issues.
- Haiku and Sonnet both supplied usable labels on {d["paired"]} of {d["audit"]} topic-stratified audit rows. They agreed on topic for {d["topic_agreement"]}, stance for {d["stance_agreement"]} and both for {d["joint_agreement"]} of those pairs.
- Exact span failures totaled {d["span_failures"]} across initial, retry and audit calls.
- No-transcript leak probes matched {d["haiku_hits"]} (Haiku) and {d["sonnet_hits"]} (Sonnet) of {len(q)} validation labels. Either match flags a row as leaked ({d["either_hits"]} total). A match can occur by chance.

## Expanding windows

| Fold | Fit through | Fit N | First validation record | Last validation record | Validation N |
|---|---|---:|---|---|---:|
{windows}

Four consecutive blocks of distinct train episode dates keep ties together.
Each fit uses all blocks before the validation block. Each validation T1 row supplies one target.
Twins receive topic and date only. Content queries use a neutral topic template.
Each fold rebuilds T2 histories, T3 axis assignments and the BGE cosine cutoff.
Dynamic rounds an axis position directly. Axis polarity can differ from agreement with a topic proposition.
The topic vocabulary was fixed across train. Coverage means the topic occurred in the fit window.
Abstentions count as errors. Macro-F1 averages active stance labels.
Intervals use 1,000 paired question bootstrap draws with seed 0. Repeated topics and episodes can make these intervals too narrow.

Frozen split SHA-256 `{cfg["split_sha256"]}`

## Topic distribution

| Train topic | Records | Share |
|---|---:|---:|
{topics}
""")
    print("Train CV report", (output / "README.md").resolve())
