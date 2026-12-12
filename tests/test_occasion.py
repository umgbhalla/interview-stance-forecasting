import pandas as pd
import pytest

from decode_predict.occasion import build_context, mix


def fixture():
    coding = pd.read_csv("configs/ben-affleck-situations.csv")
    dates = pd.DataFrame(
        {"appearance_id": ["p2", "g2KKhmgelEw"], "date": ["2004-03-16", "2021-12-16"]}
    )
    return (
        dates,
        coding[coding.appearance_id.isin(dates.appearance_id)],
        pd.read_csv("configs/appearance-releases.csv"),
    )


def test_calendar_offsets_and_count_once():
    dates, coding, films = fixture()
    out = build_context(dates, coding, films)
    assert out.days_to_release.tolist() == [10, 1]
    assert out.promotional.all() and out.days_since_trigger.iloc[1] == 1
    mapping = dates.assign(episode_id=dates.appearance_id)
    q = pd.DataFrame({"episode_id": ["p2", "p2"], "question_id": ["q1", "q2"]})
    summary = mix(out, q, mapping)
    assert summary.loc["press_tour"].tolist() == [1, 1, 2]
    with pytest.raises(ValueError, match="repeated"):
        mix(out, pd.concat([q, q]), mapping)


def test_context_rejects_unknown_values_unverified_sources_and_wrong_windows():
    dates, coding, films = fixture()
    for bad in (
        coding.assign(medium="novel"),
        coding.assign(trigger_source=""),
        coding.assign(occasion_secondary="other"),
        coding.iloc[:1],
    ):
        with pytest.raises(ValueError):
            build_context(dates, bad, films)
    for age in [-31, 61]:
        releases = films.copy()
        releases.loc[releases.project_promoted == "Jersey Girl", "release_date"] = (
            (pd.Timestamp("2004-03-16") + pd.Timedelta(days=age)).date().isoformat()
        )
        with pytest.raises(ValueError, match="release"):
            build_context(dates, coding, releases)
