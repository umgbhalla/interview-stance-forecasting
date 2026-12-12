import json
from hashlib import sha256

import pandas as pd
import pytest
import yaml

from decode_predict.label_report import alpha, build


def test_nominal_alpha_finite_sample():
    assert alpha([]) is None
    assert alpha([(0, 0)]) is None
    assert alpha([(0, 0), (1, 1)]) == 1
    assert alpha([(0, 1), (1, 0)]) == pytest.approx(-0.5)
    assert alpha([(0, 0), (0, 1), (1, 1)]) == pytest.approx(4 / 9)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tables = tmp_path / "data/derived/demo"
    tables.mkdir(parents=True)
    split = json.dumps({"train": ["episode"], "held_out": ["test"]}).encode()
    (tables / "splits.json").write_bytes(split)
    sub = tmp_path / "demo.yaml"
    sub.write_text(
        yaml.safe_dump({"subject": "demo", "split_sha256": sha256(split).hexdigest()})
    )
    bank = tmp_path / "research"
    bank.mkdir()
    (bank / "topic_bank.csv").write_text("id,parent\nE01,\nE01.1,E01\nE01.2,E01\n")
    frame = pd.DataFrame(
        {
            "source_id": [str(i) for i in range(100)],
            "episode_id": "episode",
            "topic_code": "E01.1",
            "claim_id": "work",
            "sign": [0, 1] * 50,
            "quote": "PRIVATE",
        }
    )
    gold = tmp_path / "gold.parquet"
    frame.to_parquet(gold)
    versions = []
    for size in [90, 89]:
        path = tmp_path / f"v{size}"
        path.mkdir()
        versions.append(path)
        frame.iloc[:size].assign(topic_code="E01.2").to_parquet(path / "t1.parquet")
        frame.iloc[size:].to_parquet(path / "review_queue.parquet")
        frame.to_parquet(path / "haiku.parquet")
        b = frame.copy()
        b.loc[99, "sign"] = -1
        b.loc[0, "claim_id"] = "different"
        b.loc[1, "sign"] = None
        b.iloc[::-1].to_parquet(path / "sonnet.parquet")
    return sub, gold, versions, tmp_path / "out"


def test_two_versions_keep_full_denominator_and_queued_disagreement(inputs):
    build(*inputs)
    out = inputs[-1]
    results = json.loads((out / "quality.json").read_text())["versions"]
    first = results["v90"]
    assert first["gold_threshold_met"] and not results["v89"]["gold_threshold_met"]
    assert first["correct"] == {"topic_code": 0, "parent": 90, "sign": 90}
    assert first["queue"] == first["queued_gold"] == 10
    assert first["paired"]["sign"] == 98 and first["alpha"]["sign"] < 1
    assert first["alpha"]["parent"] is None
    assert first["different_claim_pairs"] == 1
    assert "PRIVATE" not in (out / "README.md").read_text()


def test_wrong_claim_cannot_earn_sign_credit(inputs):
    path = inputs[2][0] / "t1.parquet"
    data = pd.read_parquet(path)
    data.loc[0, "claim_id"] = "other"
    data.to_parquet(path)
    build(*inputs)
    result = json.loads((inputs[-1] / "quality.json").read_text())["versions"]["v90"]
    assert result["wrong_claim_gold"] == 1 and not result["gold_threshold_met"]


@pytest.mark.parametrize(
    "case", ["overlap", "held", "incomplete", "duplicate", "split"]
)
def test_invalid_scope_fails_closed(inputs, case):
    sub, gold, versions, out = inputs
    data = pd.read_parquet(gold)
    if case == "overlap":
        data.iloc[:1].to_parquet(versions[0] / "review_queue.parquet")
    elif case == "held":
        data.assign(episode_id="test").to_parquet(gold)
    elif case == "incomplete":
        data.iloc[:-1].to_parquet(gold)
    elif case == "duplicate":
        data.assign(source_id="one").to_parquet(gold)
    else:
        sub.write_text("subject: demo\nsplit_sha256: changed")
    with pytest.raises(ValueError):
        build(*inputs)
    assert not out.exists()
