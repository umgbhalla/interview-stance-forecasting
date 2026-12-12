import csv
import json
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from decode_predict.audit_design import allocate, audit, corrected_mean, draw


def data():
    return [
        {"episode_id": episode, "source_id": f"{episode}:{i}", "sign": s, "stance": s}
        for episode, signs in [("a", [-1, -1, 0, 1, 1, 1]), ("b", [1, 1])]
        for i, s in enumerate(signs)
    ]


def test_draw_has_positive_inclusion_and_fixed_cell_sizes():
    records = data()
    design = draw(records, 5, "first")
    assert design == draw(records[::-1], 5, "first")
    selected = [r for r in design if r["selected"]]
    assert len(selected) == 5
    assert sum(r["weight"] for r in selected) == pytest.approx(len(records))
    assert {(r["episode_id"], r["machine_sign"]) for r in selected} == {
        ("a", -1),
        ("a", 0),
        ("a", 1),
        ("b", 1),
    }
    for r in design:
        assert 0 < r["inclusion_probability"] <= 1
        assert r["selected"] == (r["rank"] <= r["n_h"])
    assert allocate({"a": 1, "b": 1}, 2) == {"a": 1, "b": 1}
    for size in (3, 9):
        with pytest.raises(ValueError):
            draw(records, size, "first")
    with pytest.raises(ValueError):
        draw(records + records, 5, "first")


def test_inverse_probability_residuals_are_not_unweighted_subset_means():
    design = draw(data(), 4, "first")
    losses = {r["source_id"]: 0.25 for r in design}
    human = {r["source_id"]: 0.25 for r in design if r["selected"]}
    key = next(r["source_id"] for r in design if r["N_h"] == 3 and r["selected"])
    human[key] = 0.75
    scores = corrected_mean(design, losses, human)
    assert scores["machine_mean"] == 0.25
    assert scores["human_subset_mean"] == 0.375
    assert scores["dsl_mean"] == pytest.approx(0.25 + 3 * 0.5 / 8)
    with pytest.raises(ValueError):
        corrected_mean(design, losses, {})
    with pytest.raises(ValueError):
        corrected_mean(design, losses, {**human, key: float("nan")})
    with pytest.raises(ValueError):
        corrected_mean(design, {**losses, "excluded": 1}, human)
    design[0]["inclusion_probability"] = 0
    with pytest.raises(ValueError):
        corrected_mean(design, losses, human)


def test_sheet_is_blind_and_replay_preserves_reviews(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("data/raw/test")
    out = Path("data/derived/test")
    for folder in (root, out, Path("audits")):
        folder.mkdir(parents=True)
    subject = Path("test.yaml")
    subject.write_text("subject: test")
    split = json.dumps({"train": ["a", "b"], "held_out": ["future"]}).encode()
    (out / "splits.json").write_bytes(split)
    (out / "manifest.csv").write_text("id,url\na,example.org\nb,example.com\n")
    records = [
        {
            **r,
            "date": "2020-01-01",
            "question_id": r["source_id"],
            "question": "Why?",
            "answer": "Good.",
            "target": "film",
            "span_start": 0,
            "span_end": 5,
            "attribution_method": "publisher_label",
        }
        for r in data()
    ]
    pq.write_table(pa.Table.from_pylist(records), root / "host_records.parquet")
    plan = {
        "version": "v1",
        "exclude_questions": {"a:1": "excluded"},
        "size": 5,
        "seed": "first",
        "frame_sha256": sha256(
            json.dumps(records, sort_keys=True).encode()
        ).hexdigest(),
        "split_sha256": sha256(split).hexdigest(),
    }
    path = Path("audits/test.yaml")
    path.write_text(yaml.safe_dump(plan))
    audit(subject)
    sheet = root / "audit-v1.csv"
    with sheet.open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows) == 5
        and not {"machine_sign", "selected", "weight", "stance"} & rows[0].keys()
    )
    assert "a:1" not in (out / "audit-eligible-v1.csv").read_text()
    rows[0]["notes"] = "human edit"
    with sheet.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    audit(subject)
    assert "human edit" in sheet.read_text()
    path.write_text(yaml.safe_dump({**plan, "size": 6}))
    with pytest.raises(ValueError, match="design changed"):
        audit(subject)
    (out / "splits.json").write_text('{"train":[],"held_out":[]}')
    with pytest.raises(ValueError, match="split"):
        audit(subject)


def test_negative_strata_keep_original_three_way_signs():
    design = draw(data(), 3, "coarse", by_negative=True)
    assert sum(r["selected"] for r in design) == 3
    assert {r["source_id"]: r["machine_sign"] for r in design} == {
        r["source_id"]: r["sign"] for r in data()
    }
    assert {
        r["N_h"] for r in design if r["episode_id"] == "a" and r["machine_sign"] >= 0
    } == {4}
