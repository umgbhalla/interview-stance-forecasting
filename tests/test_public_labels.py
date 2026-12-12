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
