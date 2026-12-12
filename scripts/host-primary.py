"""Freeze a primary model using screened training questions only."""

import argparse
import ast
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from decode_predict.host_eval import evaluate_predictions, load_train, sha
from decode_predict.primary import (
    INPUTS,
    coverage_matched,
    freeze,
    nested_cv,
    select,
)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def prompt_hashes(root):
    # Bind literal prompt templates separately from the full code and schema.
    result = {}
    for file in ("questions.py", "host_features.py", "transform/extract.py"):
        tree = ast.parse((root / file).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.lower() == "prompt"
                and isinstance(node.value, ast.Constant)
            ):
                result[f"{file}:{node.lineno}"] = digest(ast.literal_eval(node.value))
    if len(result) != 5:
        raise ValueError("review changed transformation prompts before registration")
    return result


def run(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    pred, grid = nested_cv(rows)
    pred["log_loss"] = -np.log(
        np.maximum(np.where(pred.sign < 0, pred.p_neg, 1 - pred.p_neg), 1e-15)
    )
    pred["brier"] = (pred.p_neg - pred.sign.lt(0).astype(float)) ** 2
    pred.to_csv(out / "predictions.csv", index=False)
    grid.to_csv(out / "selection.csv", index=False)
    scores, loo = evaluate_predictions(pred)
    scores.to_csv(out / "scores.csv", index=False)
    loo.to_csv(out / "leave-one-episode-out.csv", index=False)
    matched = coverage_matched(pred)
    matched.to_csv(out / "matched-predictions.csv", index=False)
    evaluate_predictions(matched)[0].to_csv(out / "matched-coverage.csv", index=False)
    decisions, inner = select(rows)
    model, logistic = freeze(rows, decisions)
    joblib.dump(logistic, out / "logistic.joblib")
    joblib.dump(model, out / "model.joblib")
    record = {
        "policy": asdict(model.policy),
        "logistic": asdict(decisions["logistic"]),
        "loss_grid": {str(k): v for k, v in inner.items()},
        "logistic_sha256": sha(out / "logistic.joblib"),
        "model_sha256": sha(out / "model.joblib"),
        "prediction_sha256": sha(out / "predictions.csv"),
        "questions": rows.question_id.nunique(),
        "records": len(rows),
        "episodes": rows.episode_id.nunique(),
        "validation_questions": pred.question_id.nunique(),
        "validation_episodes": pred.episode_id.nunique(),
    }
    print(out.name, record, flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=Path("data/raw/ben-affleck/host_inputs.parquet")
    )
    parser.add_argument("--tables", type=Path, default=Path("data/derived/ben-affleck"))
    parser.add_argument(
        "--audit", type=Path, default=Path("configs/audits/ben-affleck.yaml")
    )
    parser.add_argument("--out", type=Path, default=Path("runs/host-primary"))
    args = parser.parse_args()
    t = args.tables
    rows = load_train(args.inputs, t, args.audit)
    features = pd.read_parquet(t / "host_features.parquet")
    if set(features.question_id) != set(rows.question_id):
        raise ValueError("features must match screened question IDs")
    columns = ["question_id", *[c for c in INPUTS if c.startswith("q_")]]
    rows = rows.merge(features[columns], on="question_id", validate="many_to_one")
    if rows[INPUTS].isna().any().any():
        raise ValueError("missing host features")
    source = Path("src/decode_predict")
    code = [
        Path(__file__),
        Path("uv.lock"),
        *[
            source / f"{name}.py"
            for name in (
                "host_eval",
                "primary",
                "cv",
                "score",
                "drift",
                "host_features",
                "questions",
                "transform/model",
                "transform/extract",
                "transform/tables",
            )
        ],
    ]
    code_hashes = {f.name: sha(f) for f in code}
    prompts = prompt_hashes(source)
    files = [
        args.inputs,
        args.audit,
        Path("configs/ben-affleck.yaml"),
        *[
            t / f
            for f in (
                "host_features.parquet",
                "host_labels.parquet",
                "manifest.csv",
                "splits.json",
                "audit-eligible-train-host-v1.csv",
            )
        ],
    ]
    manifest = {
        "code": code_hashes,
        "code_sha256": digest(code_hashes),
        "prompts": prompts,
        "prompts_sha256": digest(prompts),
        "data": {p.name: sha(p) for p in files},
    }
    for track, subset in [
        ("publisher", rows[rows.attribution_method == "publisher_label"]),
        ("inclusive", rows),
    ]:
        manifest[track] = run(subset.reset_index(drop=True), args.out / track)
    (args.out / "registration.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
