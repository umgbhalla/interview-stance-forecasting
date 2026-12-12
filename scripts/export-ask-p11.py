"""Export the exploratory full-TRAIN framing model for offline ASK use."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from decode_predict import framing, p7
from decode_predict.host_eval import sha


def export(scale, folder, topics, frames):
    receipt = Path("reports/train/framing/receipt.json")
    if (
        sha(receipt)
        != "33ef9bae3da6d25465f057328fdcdc40c05b645600292a9966030004a1d2fe43"
    ):
        raise ValueError("Framing receipt changed")
    saved = json.loads(receipt.read_text())
    if sha(Path(framing.__file__)) != saved["pins"]["framing.py"]:
        raise ValueError("Framing code changed")
    rows = framing.attach(p7.training(scale, folder, topics), frames, topics)
    model = framing.FramedP3(rows)
    for ref, values in model.effects(rows.drop_duplicates("question_id")).items():
        expected = saved["negative_vs"][ref]
        np.testing.assert_allclose(
            values,
            [
                expected[k][0]
                for k in ("log_odds", "odds_ratio", "probability_difference")
            ],
            rtol=0,
            atol=1e-12,
        )
    state = {
        "cells": model.cells[framing.KEYS].to_dict("records"),
        "alpha": model.alpha.tolist(),
        "system": model.system.tolist(),
    }
    path = receipt.with_name("ask-p11.json")
    path.write_text(
        json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(len(model.cells), sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("scale", "folder", "topics", "frames"):
        parser.add_argument("--" + field, type=Path, required=True)
    with threadpool_limits(1):
        export(**vars(parser.parse_args()))
