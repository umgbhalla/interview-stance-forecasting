import csv
import json
from pathlib import Path

import pytest

from decode_predict.transform import pilot


def test_stratified_draw():
    frame = {str(i): i == 0 for i in range(40)}
    a = pilot.design(frame, "seed", 20)
    assert a == pilot.design(dict(reversed(list(frame.items()))), "seed", 20)
    assert len({r["source_id"] for r in a}) == 20
    assert sum(1 / r["probability"] for r in a) == pytest.approx(40)
    assert a[-1]["source_id"] == "0" and a[-1]["probability"] == 1
    with pytest.raises(ValueError):
        pilot.design(frame, "seed", 31)


def test_pilot_rounds(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    inputs = {str(i): "train" for i in range(40)}
    calls = []

    def run(n=None, p="p1"):
        return pilot.review(
            tmp_path,
            "stance",
            {"seed": "a", "size": 20},
            inputs,
            inputs,
            p,
            lambda k: calls.append(k) or k,
            number=n,
        )

    def grade(n, errors):
        path = Path(f"runs/pilot/stance-{n}.csv")
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows):
            for field in pilot.FIELDS:
                row[field + "_ok"] = "no" if i < errors.get(field, 0) else "yes"
                row[field + "_reason"] = "checked source"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    with pytest.raises(ValueError, match="Missing graded"):
        run()
    assert not calls
    run(1)
    with pytest.raises(ValueError, match="Missing verdict"):
        run()
    grade(1, {"sign": 3})
    with pytest.raises(ValueError, match="Failed pilot"):
        run()
    with pytest.raises(ValueError, match="revise"):
        run(2)
    run(2, "p2")
    assert len(calls) == 40 and sorted(calls[:20]) == sorted(calls[20:])
    grade(2, {"topic": 4, "sign": 2})
    assert run(None, "p2")["passed"]
    with pytest.raises(ValueError, match="prompt"):
        run(None, "p3")
    grade(2, {})
    with pytest.raises(ValueError, match="Preserve"):
        run(None, "p2")
    inputs["new"] = "train"
    with pytest.raises(ValueError, match="Preserve"):
        run(None, "p2")
    assert len(calls) == 40


def test_no_pass_by_abstention():
    rows = [
        {
            "source_id": k,
            "status": "rejected",
            "topic_ok": "absent",
            "topic_reason": "fragment",
        }
        for k in range(30)
    ]
    assert not pilot.evaluate(rows, ("topic",))["passed"]
    rows[0]["status"] = "accepted"
    with pytest.raises(ValueError, match="Grade every"):
        pilot.evaluate(rows, ("topic",))


@pytest.mark.parametrize("fail", [True, False])
def test_spot_check_stops_before_next_batch(monkeypatch, tmp_path, fail):
    monkeypatch.chdir(tmp_path)
    inputs = {str(k): "train" for k in range(60)}
    calls = []

    def infer(k):
        calls.append(k)
        return {"topic": k}

    def grade(name, ok=True):
        path = Path("runs/pilot") / (name + ".csv")
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row.update(topic_ok="yes" if ok else "no", topic_reason="compared source")
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        return rows

    params = (
        tmp_path,
        "tags",
        {"size": 20, "seed": "seed"},
        inputs,
        inputs,
        "hash",
        infer,
    )
    pilot.review(*params, fields=("topic",), number=1)
    grade("tags-1")
    pilot.review(*params, fields=("topic",))
    calls.clear()

    def scale():
        return pilot.batches(
            tmp_path, "tags", inputs, infer, "hash", ("topic",), size=40
        )

    with pytest.raises(ValueError, match="Grade spot"):
        scale()
    assert len(calls) == 40
    rows = grade("spot-tags-1-b1", not fail)
    assert len(rows) == 2 and all(
        float(r["probability"]) == 0.05 and r["seed"] for r in rows
    )
    if fail:
        with pytest.raises(ValueError, match="re-pilot"):
            scale()
        assert len(calls) == 40
        grade("spot-tags-1-b1")
        with pytest.raises(ValueError, match="Preserve"):
            scale()
        return
    with pytest.raises(ValueError, match="Grade spot"):
        scale()
    grade("spot-tags-1-b2")
    assert list(scale()) == list(inputs)
    assert len(calls) == 60
    path = tmp_path / "pilot/spot-tags-1-b1.json"
    path.write_text(path.read_text().replace('"topic"', '"tampered"'))
    with pytest.raises(ValueError, match="Preserve"):
        scale()


def test_examples_require_approved_unchanged_source(tmp_path, monkeypatch):
    from hashlib import sha256

    monkeypatch.chdir(tmp_path)
    path = Path("runs/pilot/stance-2.csv")
    path.parent.mkdir(parents=True)
    (tmp_path / "pilot").mkdir()
    record = {
        "quote": "I like Bob",
        "target": "acting",
        "topic": "performance",
        "valid": True,
        "stance": 1,
        "span_start": 0,
        "span_end": 10,
    }
    pilot.save(tmp_path / "pilot/stance-2.json", {"id": record})
    cfg = {"mask_names": "Bob", "name": "Alice", "aliases": []}
    answers = {"id": {"text": "I like Bob"}}
    for verdict in ("yes", "no"):
        row = {
            "source_id": "id",
            "output_hash": pilot.digest(record),
            **{k + "_ok": "yes" for k in pilot.FIELDS},
            "sign_ok": verdict,
        }
        with path.open("w") as f:
            w = csv.DictWriter(f, fieldnames=row)
            w.writeheader()
            w.writerow(row)
        plan = {
            "examples": ["id"],
            "grades_sha256": sha256(path.read_bytes()).hexdigest(),
        }
        if verdict == "yes":
            shots, excluded = pilot.examples(tmp_path, plan, answers, cfg)
            assert excluded == {"id"} and shots[0]["quote"] == "I like PERSON"
            with pytest.raises(ValueError, match="span mismatch"):
                pilot.examples(tmp_path, plan, {"id": {"text": "changed"}}, cfg)
        else:
            with pytest.raises(ValueError, match="Unverified"):
                pilot.examples(tmp_path, plan, answers, cfg)


@pytest.mark.parametrize("correct,passed", [(26, False), (27, True)])
def test_host_target_gate(correct, passed):
    fields = ("speaker", "quote", "topic", "target")
    rows = [
        {
            "source_id": str(i),
            "status": "accepted",
            **{k + "_reason": "source checked" for k in fields},
            **{k + "_ok": "yes" for k in fields},
            "target_ok": "yes" if i < correct else "no",
        }
        for i in range(30)
    ]
    assert pilot.evaluate(rows, fields)["passed"] is passed
    rows[0]["target_ok"] = "no"
    assert not pilot.evaluate(rows[:4], fields, spot=True)["passed"]


@pytest.mark.parametrize(("correct", "passed"), [(26, False), (27, True)])
def test_tag_precision_required_for_each_field(correct, passed):
    fields = ("q_target_type", "q_format")
    rows = [
        {
            "source_id": str(i),
            "status": "accepted",
            "q_target_type_reason": "checked host wording",
            "q_target_type_ok": "yes",
            "q_format_reason": "checked host wording",
            "q_format_ok": "yes" if i < correct else "no",
        }
        for i in range(30)
    ]
    assert pilot.evaluate(rows, fields)["passed"] is passed
    assert pilot.evaluate(rows, fields, spot=True)["passed"] is passed


def test_question_tag_spot_uses_fresh_ids(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "raw"
    root.mkdir()
    inputs = {str(i): "train" for i in range(75)}
    fields = ("q_format",)

    def infer(key):
        return {"q_format": "unknown"}

    args = (
        root,
        "question-tags",
        {"size": 30, "seed": "test"},
        inputs,
        inputs,
        "hash",
        infer,
    )
    pilot.review(*args, fields=fields, number=1)
    folder = Path("runs/pilot")
    sheet = folder / "question-tags-1.csv"
    with sheet.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.update(q_format_ok="yes", q_format_reason="checked")
    with sheet.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    pilot.review(*args, fields=fields)
    with pytest.raises(ValueError, match="Grade spot"):
        pilot.batches(root, "question-tags", inputs, infer, "hash", fields)
    spot = json.loads((folder / "spot-question-tags-1-b1.json").read_text())
    assert spot["emitted"] == 75 and len(spot["sample"]) == 30
    assert not {r["source_id"] for r in rows} & {r["source_id"] for r in spot["sample"]}
    assert all(r["probability"] == 30 / 45 for r in spot["sample"])
    path = folder / "spot-question-tags-1-b1.csv"
    with path.open() as f:
        spot_rows = list(csv.DictReader(f))
    for row in spot_rows:
        row.update(q_format_ok="yes", q_format_reason="checked source")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=spot_rows[0])
        writer.writeheader()
        writer.writerows(spot_rows)
    outputs = pilot.batches(root, "question-tags", inputs, infer, "hash", fields)
    assert outputs.keys() == inputs.keys()


def test_host_teacher_preserves_ratings_and_excludes_seen_text(monkeypatch, tmp_path):
    from hashlib import sha256

    from decode_predict.transform import host_teacher as teacher

    monkeypatch.chdir(tmp_path)
    folder = Path("runs/pilot")
    folder.mkdir(parents=True)
    (tmp_path / "pilot").mkdir()
    texts = {"a": "A", "b": "B", "c": "A", **{str(i): str(i) for i in range(70)}}
    pilot.save(folder / "question-tags-draw.json", {"input_hash": pilot.digest(texts)})
    (folder / "spot-question-tags-6-b1.csv").write_text("source_id\nb\n")
    output = {"q_framing": "friendly", "q_controversy": False, "q_relationship": "omit"}
    raw = tmp_path / "pilot/question-tags-4.json"
    pilot.save(raw, {"a": output})
    sheet = folder / "question-tags-4.csv"
    row = {
        "source_id": "a",
        "output_hash": pilot.digest(output),
        **{k + "_ok": "yes" for k in ("speaker", "quote", *teacher.FIELDS)},
    }
    with sheet.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    monkeypatch.setattr(teacher, "GRADE_HASH", sha256(sheet.read_bytes()).hexdigest())
    monkeypatch.setattr(teacher, "EXAMPLES", ["a"])
    prompt, fresh = teacher.prepare(tmp_path, texts)
    assert "friendly" in prompt and "q_relationship" not in prompt
    assert fresh.keys() == texts.keys() - {"a", "b", "c"}

    def fake(root, model, request, fields):
        assert request.startswith(prompt) and model == teacher.model.BULK
        return {"q_framing": "neutral", "q_controversy": False}

    monkeypatch.setattr(teacher.model, "ask", fake)

    def run(number):
        return teacher.review_cues(
            tmp_path, texts, dict.fromkeys(texts, "host"), number
        )

    run(1)
    path = folder / "host-cues-1.csv"
    with path.open() as f:
        grades = list(csv.DictReader(f))
    for grade in grades:
        for name in ("speaker", "quote", *teacher.CUES):
            grade[name + "_ok"] = "yes"
            grade[name + "_reason"] = "verified"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grades[0]))
        writer.writeheader()
        writer.writerows(grades)
    with pytest.raises(ValueError, match="Grade spot"):
        run(None)
    receipt = json.loads((folder / "spot-host-cues-1-b1.json").read_text())
    assert receipt["inputs"] == 40 and len(receipt["sample"]) == 2 and receipt["seed"]
    assert all(r["probability"] == 0.05 for r in receipt["sample"])
    assert not {r["source_id"] for r in grades} & {
        r["source_id"] for r in receipt["sample"]
    }
    raw.write_text(raw.read_text().replace("friendly", "neutral"))
    with pytest.raises(ValueError, match="Unapproved"):
        teacher.prepare(tmp_path, texts)
    sheet.write_text("modified")
    with pytest.raises(ValueError, match="Changed teacher"):
        teacher.prepare(tmp_path, texts)
