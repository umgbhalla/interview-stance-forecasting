import pandas as pd
import pytest

from decode_predict.public_labels import IDS, project


def fixture_rows():
    return pd.DataFrame(
        [
            {
                **dict.fromkeys(IDS, "sample"),
                "model_eligible": True,
                "split": "train",
                "topic_code": "E01",
                "sign": 0,
                "date": "2020-01-02",
                "evidence_span": "private",
                "answer_turn": "private",
                "target": "private",
                "claim": "private",
            }
        ]
    )


def export(rows):
    return project(
        rows,
        [{"question_id": "sample", "topic_code": "E01", "parent_code": "E01"}],
        {"E01": "E01", "X02": "X02"},
    )


def test_public_projection():
    rows = fixture_rows()
    result = export(pd.concat([rows, rows.assign(model_eligible=False)]))
    assert len(result) == 1
    assert list(result) == [
        "stance_id",
        "source_id",
        "question_id",
        "episode_id",
        "appearance_id",
        "date",
        "sign",
        "answer_topic_code",
        "host_topic_code",
        "host_parent_code",
    ]
    assert "private" not in result.to_csv(index=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "other"),
        ("date", "private"),
        ("stance_id", "private text"),
        ("sign", None),
        ("sign", 3),
        ("topic_code", "X02"),
        ("topic_code", "bad"),
        ("question_id", "different"),
    ],
)
def test_reject_bad_inputs(field, value):
    with pytest.raises(ValueError):
        export(fixture_rows().assign(**{field: value}))


def test_state_integrity():
    import json
    from hashlib import sha256

    from decode_predict.public_labels import verify_state

    state = {
        "cells": [{"parent": "E01", "leaf": "E01", "occasion": "press_tour"}],
        "alpha": [0.1],
        "mass": [1.0],
        "outcomes": [0.0],
        "system": [[1.0]],
        "last_date": "2024-11-13",
    }
    arrays = {k: state[k] for k in ("alpha", "mass", "outcomes", "system")}
    arrays["kernel"] = [[1.5**2 + 0.75**2 + 0.5**2 + 0.5**2]]
    expected = {
        k: sha256(json.dumps(v).encode()).hexdigest() for k, v in arrays.items()
    }
    expected["cells"] = 1
    verify_state(json.dumps(state), expected)
    for patch in (
        {"alpha": [0.2]},
        {"claim": "private"},
        {"cells": state["cells"] * 2},
    ):
        with pytest.raises(ValueError):
            verify_state(json.dumps(state | patch), expected)


def test_public_id_length_limit():
    assert len(export(fixture_rows().assign(stance_id="a" * 40))) == 1
    with pytest.raises(ValueError, match="Invalid ID"):
        export(fixture_rows().assign(stance_id="a" * 41))
