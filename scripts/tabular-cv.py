"""Replay frozen TRAIN T1 and T3 for the all-source and publisher tracks."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from decode_predict.cv import folds
from decode_predict.drift import DriftTwin
from decode_predict.tabular import (
    MODELS,
    HybridTwin,
    TabularTwin,
    build_t2,
    tabpfn_checkpoint,
)
from decode_predict.tabular_cv import missing_counts, write_comparison


def run_track(t1, t3, dates, out):
    parts = []
    missing = []
    checkpoint = tabpfn_checkpoint()
    answers = {name: [] for name in (*MODELS, "hybrid-tree", "drift")}
    for i, (fit, valid) in enumerate(folds(t1, dates), 1):
        print(out.name, i, len(fit), len(valid), flush=True)
        inputs = valid[["topic", "date"]]
        parts.append(
            inputs.assign(
                fold=i,
                fit_n=len(fit),
                fit_end=fit.date.max(),
                question_id=valid.source_id,
                episode_id=valid.episode_id,
                covered=valid.topic.isin(fit.topic),
                gold_stance=valid.stance,
            )
        )
        drift = DriftTwin()
        drift.fit(fit)
        rates = drift.predict_stance_proba(valid)
        answers["drift"].extend((rates.argmax(axis=1) - 2).tolist())
        parts[-1]["drift_p_neg"] = rates[:, :2].sum(axis=1)
        table = build_t2(fit)
        for name in MODELS:
            twin = TabularTwin(name, checkpoint=checkpoint)
            twin.fit(table)
            answers[name].extend(twin.predict(inputs))
        hybrid = HybridTwin(t3)
        hybrid.fit(fit)
        answers[hybrid.name].extend(hybrid.predict(inputs))
        missing.extend(dict(fold=i, **row) for row in hybrid.quote_abstentions)
    q = pd.concat(parts, ignore_index=True)
    write_comparison(q, answers, out)
    q.join(pd.DataFrame(answers)).to_csv(out / "tabular-predictions.csv", index=False)
    counts = missing_counts(q, missing)
    pd.DataFrame(counts).to_csv(out / "hybrid-missing.csv", index=False)
    with (out / "tabular.md").open("a") as report:
        report.write("\n## Missing M5 quote inputs by fold\n\n")
        for row in counts:
            report.write(
                f"- Fold {row['fold']} {row['stage']} had {row['missing_quote']} missing inputs out of {row['inputs']}.\n"
            )
    pd.DataFrame(
        missing,
        columns=[
            "fold",
            "stage",
            "topic",
            "date",
            "reason",
            "missing_inputs",
        ],
    ).to_csv(out / "quote-abstentions.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    data = args.tables
    raw = (data / "splits.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != cfg["split_sha256"]:
        raise ValueError("Frozen split checksum mismatch")
    split = json.loads(raw)
    train = set(split["train"])
    manifest = pd.read_csv(data / "manifest.csv").set_index("id", verify_integrity=True)
    dates = manifest.loc[sorted(train), "date"]
    t1, t3 = [pd.read_parquet(data / f"{name}.parquet") for name in ("t1", "t3")]
    if (
        train.intersection(split["held_out"])
        or not t1.source_id.is_unique
        or any(
            not frame.episode_id.map(dates).eq(frame.date).all() for frame in (t1, t3)
        )
    ):
        raise ValueError("Expected unique T1 sources and frozen train dates only")
    for name, selected in (
        ("all", dates),
        ("publisher", dates[manifest.loc[dates.index, "source"] == "publisher_label"]),
    ):
        run_track(
            t1[t1.episode_id.isin(selected.index)],
            t3[t3.episode_id.isin(selected.index)],
            selected.tolist(),
            args.output / name,
        )


if __name__ == "__main__":
    main()
