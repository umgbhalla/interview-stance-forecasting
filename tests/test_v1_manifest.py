import pytest

from decode_predict.v1_manifest import fresh, save


def test_draw_is_order_invariant_unique_and_new_only():
    rows = {str(i): {"question_id": str(i // 2)} for i in range(180)}
    lanes = {k: "legacy" if int(k) < 20 else "print" for k in rows}
    sample = fresh(rows, lanes)
    assert list(fresh(dict(reversed(list(rows.items()))), lanes)) == list(sample)
    assert len(sample) == len({r["question_id"] for r in sample.values()}) == 50
    assert all(lanes[k] == "print" for k in sample)
    with pytest.raises(ValueError):
        fresh({k: rows[k] for k in list(rows)[:50]}, lanes)


def test_no_replacement(tmp_path):
    path = tmp_path / "batch-001/blind.json"
    assert save(path, {"a": 1}) == save(path, {"a": 1})
    with pytest.raises(ValueError):
        save(path, {"b": 2})
