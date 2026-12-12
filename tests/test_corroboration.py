import pandas as pd
import pytest

from decode_predict.corroboration import agreement_interval, grade_evidence


def sample():
    return pd.DataFrame(
        {
            "source_id": list("abcd"),
            "episode_id": list("abcd"),
            "appearance_id": list("abcd"),
            "tour_id": "tour",
            "date": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
            "split": "train",
            "medium": "junket",
            "tsp": 3,
            "duration_seconds": [180, 180, 1200, 60],
            "item_id": "x",
            "polarity": [1, -1, 1, 1],
            "sign": [1, -1, 1, -1],
            "attribution_verified": True,
            "quote_verified": True,
            "self_authored": False,
            "mode": "own",
            "explicit_or_inferred": "explicit",
            "match_type": "SAME_ITEM",
        }
    )


def test_trailing_window_polarity_and_conflict():
    x = sample()
    out = grade_evidence(x)
    assert out.grade.tolist() == ["C", "B", "A", "contested"]
    assert out.headline_eligible.tolist() == [False, True, True, False]
    assert out.canonical_sign.tolist() == [1, 1, 1, -1]
    assert grade_evidence(x.iloc[:3]).grade.tolist() == ["C", "B", "A"]
    x.loc[3, "date"] = "2021-01-03"
    assert grade_evidence(x).iloc[3].grade == "C"


def test_press_day_reuploads_and_provenance():
    x = sample().iloc[:2].assign(date="2020-01-01")
    assert grade_evidence(x).grade.eq("C").all()
    assert (
        grade_evidence(x.assign(medium="print", appearance_id="same"))
        .independent_sources.eq(1)
        .all()
    )
    long = x.assign(duration_seconds=1200, medium="print")
    assert grade_evidence(long).grade.eq("A").all()
    assert grade_evidence(long.iloc[:1]).grade.iloc[0] == "B"
    for k, v in [
        ("mode", "reported"),
        ("explicit_or_inferred", "inferred"),
        ("quote_verified", False),
        ("attribution_verified", False),
        ("match_type", "RELATED"),
    ]:
        assert grade_evidence(long.assign(**{k: v})).grade.eq("C").all()
    assert (
        grade_evidence(x.iloc[:1].assign(medium="testimony", tsp=4)).grade.iloc[0]
        == "B"
    )
    with pytest.raises(ValueError, match="TRAIN"):
        grade_evidence(x.assign(split="held_out"))


def test_screen_interval_differs_from_planning_example():
    assert agreement_interval(10, 11) == pytest.approx([0.62264, 0.98377], abs=1e-5)
    assert agreement_interval(18, 20) == pytest.approx([0.69897, 0.97213], abs=1e-5)
