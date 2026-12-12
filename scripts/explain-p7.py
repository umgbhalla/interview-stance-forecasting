"""Reconstruct the historical tree ensemble on TRAIN and verify every state hash."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from decode_predict import p7
from decode_predict.host_eval import sha

ROOT = Path("reports/secondary/p7")


def graph(tree, features, scale):
    lines = [
        "digraph tree {",
        'graph [ranksep=.5,nodesep=.18,bgcolor="white",pad=.25];',
        'node [fontname="Helvetica", fontsize=12,shape=box,style="filled,rounded",color="#24665f",fillcolor="#e6f5f0",margin=".14,.1"];',
        'edge [fontname="Helvetica",fontsize=10,color="#547287"];',
    ]

    def visit(node, name):
        if "leaf_value" in node:
            lines.append(
                f'{name} [label="{node["leaf_value"]:+.5f}\\n{node["leaf_count"]} rows",fillcolor="#edf2fc",color="#486699"];'
            )
            return
        i = node["split_feature"]
        threshold = node["threshold"]
        if i < len(scale.mean_):
            threshold = threshold * scale.scale_[i] + scale.mean_[i]
            label = f"{features[i]} ≤ {threshold:.6g}"
        else:
            label = f"{features[i]} absent?"
        lines.append(f'{name} [label="{label}"];')
        for side, answer in (("left", "yes"), ("right", "no")):
            child = name + side[0]
            visit(node[side + "_child"], child)
            lines.append(f'{name} -> {child} [label="{answer}"];')

    visit(tree, "n")
    return "\n".join([*lines, "}"])


def export(scale, folder, topics):
    fit = ROOT / "history/m2-fit.json"
    assert (
        sha(fit) == "4dabb10d8da446079da445dbdfce9aa0e17fc597fbc59fa3e53b1f1d10854e8f"
    )
    receipt = json.loads(fit.read_text())
    assert sha(p7.GRID) == receipt["grid"] and sha(p7.__file__) == receipt["code"]
    rows = p7.training(scale, folder, topics)
    prefix = p7.Prefix(rows)
    assert p7.digest(prefix.state()) == receipt["preprocessing"]
    features = (
        [f"BGE PC {i + 1}" for i in range(32)]
        + p7.NUM
        + list(prefix.encoder.get_feature_names_out(p7.CAT))
    )
    contributions = []
    gains = []
    for seed, expected in zip(receipt["seeds"], receipt["models"], strict=True):
        model = p7.train(prefix, receipt["refit"]["P7a"], seed)
        raw = model.model_to_string()
        if p7.digest(raw) != expected:
            raise ValueError("Booster hash mismatch")
        (ROOT / "models" / f"{seed}.txt").write_text(raw)
        values = model.predict(prefix.x, pred_contrib=True, num_threads=1)
        np.testing.assert_allclose(
            values.sum(axis=1),
            model.predict(prefix.x, raw_score=True, num_threads=1),
            rtol=1e-9,
            atol=1e-10,
        )
        contributions.append(values[:, :-1])
        gains.append(model.feature_importance("gain"))
        if seed == 11:
            for i, tree in enumerate(model.dump_model()["tree_info"][:2], 1):
                dot = graph(tree["tree_structure"], features, prefix.scale)
                subprocess.run(
                    ["dot", "-Tsvg", "-o", str(ROOT / f"tree-{i}.svg")],
                    input=dot,
                    text=True,
                    check=True,
                )
    phi = np.mean(contributions, axis=0)
    gain = np.sum(gains, axis=0)
    table = pd.DataFrame(
        {
            "feature": features,
            "group": prefix.groups,
            "mean_abs_shap": np.average(abs(phi), weights=prefix.w, axis=0),
            "gain_fraction": gain / gain.sum(),
        }
    )
    table.sort_values("mean_abs_shap", ascending=False).to_csv(
        ROOT / "shap.csv", index=False
    )
    for name, indices in table.groupby("group").groups.items():
        print(
            name,
            round(np.average(abs(phi[:, indices].sum(axis=1)), weights=prefix.w), 6),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["scale", "folder", "topics"]:
        parser.add_argument("--" + field, type=Path, required=True)
    with threadpool_limits(limits=1):
        export(**vars(parser.parse_args()))
