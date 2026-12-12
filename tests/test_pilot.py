import csv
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
    assert len(calls) == 40 and calls[:20] == calls[20:]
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
