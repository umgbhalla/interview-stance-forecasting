import csv
import json
import re
from pathlib import Path

import pytest

from decode_predict import public_models as release


def test_public_files(tmp_path):
    out = tmp_path / "release"
    release.stage(out)
    assert {p.name for p in out.iterdir()} == {"models.json", "p11-state.json"}
    for path in out.iterdir():
        for text in re.findall(r'"([^"]*)"', path.read_text()):
            assert re.fullmatch(r"[A-Za-z0-9_.]{1,40}|[0-9a-f]{64}", text)
    state = json.loads((out / "p11-state.json").read_text())
    assert state.pop("receipt_sha256") == release.PINS["train/framing/receipt.json"]
    assert state == json.loads(Path("reports/train/framing/ask-p11.json").read_text())
    data = json.loads((out / "models.json").read_text())
    assert data["W_C_prereg_sha256"] == release.PINS["prereg/W_C.md"]
    train = data["train"]["pooled"]
    assert len(train) == 16
    assert train["P5"]["log_loss"] is None
    for row in csv.DictReader(
        Path("reports/train/framing/scores.csv").read_text().splitlines()
    ):
        if (
            row["fold"] == "pooled"
            and row["path"].startswith("P")
            and row["path"] != "P5"
        ):
            for key in release.METRICS:
                assert train[row["path"]][key] == float(row[key])
    for key, label, path in [
        ("M0", "primary", "terminal/result.json"),
        ("M1", "primary", "terminal/result.json"),
        ("P7a", "secondary", "secondary/p7/results.json"),
        ("P8", "exploratory", "exploratory/p8/exploratory.json"),
    ]:
        original = json.loads((Path("reports") / path).read_text())
        for window in ("W_A", "W_B", "pooled"):
            row = data["sealed"][window][key]
            assert row["label"] == label
            expected = (
                original["scores"][window][key]
                if label == "primary"
                else original[window]
            )
            for metric in release.METRICS:
                assert row[metric] == expected[metric]


def test_block_unapproved_content():
    state = json.loads(Path("reports/train/framing/ask-p11.json").read_text())
    state["cells"][0]["target"] = "private"
    with pytest.raises(ValueError):
        release.public_state(state)
    del state["cells"][0]["target"]
    state["system"][0][0] = "private"
    with pytest.raises(ValueError):
        release.public_state(state)
