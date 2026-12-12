import numpy as np
import pandas as pd
import pytest

from decode_predict.floor import (
    PLATFORMS,
    PROBS,
    TAX,
    WAR,
    Population,
    camp_line,
    floor_cv,
    seed_priors,
)


def sample():
    day = [1, 1, 2, 3, 4, 5, 6, 6, 7, 8]
    stance = [-1, 1, 2, 0, -2, 2, 1, -1, 1, 0]
    return pd.DataFrame(
        {
            "source_id": range(10),
            "question_id": day,
            "episode_id": day,
            "date": [f"2013-01-{d:02}" for d in day],
            "sign": np.sign(stance),
            "stance": stance,
            "weight": [0.5, 0.5, 1, 1, 1, 1, 0.5, 0.5, 1, 1],
            "topic": [WAR] * 8 + [TAX, "film"],
            "target": ["ending the Iraq war"] * 8 + ["budget", "ending the Iraq war"],
        }
    )


def test_prefix_question_weights_and_decisions():
    x = sample()
    result = floor_cv(x)
    assert len(result) == 12
    assert (result.fit_end < result.date).all()
    assert result.groupby(["question_id", "model"]).pred_sign.nunique().eq(1).all()
    chance = result[result.model == "chance"]
    np.testing.assert_allclose(chance[PROBS], 1 / 3)
    prior = result[result.model == "train-prior"]
    np.testing.assert_allclose(prior.iloc[0][PROBS].to_numpy(float), [0.3, 0.2, 0.5])
    assert prior.pred_stance.iloc[0] == 2
    camp = result[result.model == "camp-line"]
    assert camp.pred_sign.tolist() == [1, 1, 3, 3]
    assert camp.abstention_reason.tolist() == [
        "",
        "",
        "no exact policy proposition",
        "outside policy topics",
    ]
    assert camp.iloc[2:][PROBS + ["pred_stance"]].isna().all().all()
    assert "2012-democratic" in camp.source.iloc[0]
    x.loc[x.question_id >= 6, ["stance", "sign"]] = 0
    p = floor_cv(x.assign(answer="ignore"))
    for f in [p, result]:
        assert set(f.fold) == {1, 2, 3}
    cols = PROBS + ["pred_stance", "pred_sign"]
    pd.testing.assert_frame_equal(result[result.fold == 1][cols], p[p.fold == 1][cols])
    with pytest.raises(ValueError, match="training"):
        floor_cv(x.assign(split="test"))
    x.loc[7, "topic"] = "film"
    with pytest.raises(ValueError, match="conflicting"):
        floor_cv(x)


def test_camp_sources_and_time_limits():
    for start, (end, book) in PLATFORMS.items():
        for topic, items in book.items():
            for target, (cap, sign, locator) in items.items():
                row = camp_line(topic, target.upper(), start)
                assert row == camp_line(cap, target, start, bank=True)
                assert row["pred_sign"] == sign
                assert row[PROBS[sign + 1]] == 1
                assert start[:4] in row["source"] and locator in row["code"]
                assert camp_line(topic, target, end)["pred_sign"] == 3
    assert camp_line(WAR, "ending the Iraq war", "2012-09-02")["pred_sign"] == 3
    assert camp_line(WAR, "Iraq", "2013-01-01")["pred_sign"] == 3
    other = floor_cv(sample(), subject="other")
    assert other[other.model == "camp-line"].pred_sign.eq(3).all()


def test_population_requires_exact_link_known_polarity_and_published_vintage():
    x = sample().assign(item_id="id", anchor_match="same_item", polarity=-1)
    x.loc[x.question_id == 8, "anchor_match"] = "same_construct"
    priors = {
        "id": [
            Population("GSS", "TEST", "2013-01-06", "fixture", 0.6, 0.3, 0.1),
            Population("Pew", "TEST", "2013-01-08", "later", 0.5, 0.3, 0.2),
        ]
    }
    pop = floor_cv(x, priors=priors).query("model=='population'")
    assert pop.pred_sign.tolist() == [3, 3, 1, 3]
    assert pop.source.iloc[2] == "fixture"
    np.testing.assert_allclose(pop.iloc[2][PROBS].to_numpy(float), [0.1, 0.3, 0.6])
    with pytest.raises(ValueError, match="polarity"):
        floor_cv(x.assign(polarity=0), priors=priors)
    with pytest.raises(ValueError, match="distribution"):
        Population("GSS", "TEST", "2004-01-01", "fixture", 0.7, 0.4, -0.1)


def test_sparse_report_does_not_impute_abstentions(tmp_path):
    from decode_predict.host_report import external_summary

    camp = floor_cv(sample()).query("model=='camp-line'")
    report = external_summary(camp, tmp_path)
    assert "1/3 | 33.3% | 17.269 | 0.500 | 0.500" in report
    records = pd.read_csv(tmp_path / "camp-line.csv")
    assert records.rung.eq("B2").all()
    assert records[records.pred_sign == 3].p_neg.isna().all()
    missing = floor_cv(sample().assign(topic="film")).query("model=='camp-line'")
    assert "0/3 | 0.0% | — | — | —" in external_summary(missing, tmp_path)


@pytest.mark.parametrize("code", ["E05.4", "S02", "A06", "P16.1603", "P99", WAR, None])
def test_bank_code_overrides_legacy_topic(code):
    x = sample().assign(topic_code=code, target_text="ending the Iraq war")
    assert floor_cv(x).query("model=='camp-line'").pred_sign.eq(3).all()
    bank = x.drop(columns=["topic", "target"]).assign(topic_code="P16.1619")
    assert floor_cv(bank).query("model=='camp-line'").pred_sign.eq(1).all()


def test_bank_matches_are_exact_dated_and_oriented():
    x = sample().assign(item_id="aid", anchor_match="same_item", polarity=1)
    x.loc[x.question_id == 7, ["item_id", "polarity"]] = ["military", -1]
    x.loc[x.question_id == 8, "item_id"] = "entertainment"
    pop = floor_cv(x).query("model=='population'")
    np.testing.assert_allclose(pop[PROBS].iloc[0], np.array([860, 365, 88]) / 1313)
    np.testing.assert_allclose(pop[PROBS].iloc[2], np.array([492, 343, 63]) / 898)
    assert pop.pred_sign.iloc[-1] == 3
    later = x.assign(date=x.date.str.replace("2013", "2016"))
    later.loc[later.question_id == 6, "anchor_match"] = "same_construct"
    later.loc[later.question_id == 7, "anchor_match"] = pd.NA
    pop = floor_cv(later).query("model=='population'")
    assert pop.pred_sign.tolist() == [3, 3, 3, -1]
    np.testing.assert_allclose(pop[PROBS].iloc[-1], np.array([56, 9, 32]) / 97)
    assert set(seed_priors()) == {
        "aid",
        "military",
        "press",
        "permit",
        "tax",
        "ideology",
        "entertainment",
    }


def test_reviewed_policy_requires_flag_and_consistent_cap_codes():
    from decode_predict.floor import policy_eligibility

    x = sample().assign(
        ref_topic_parent="P16",
        ref_topic_leaf="P16.1619",
        ref_is_policy="yes",
        ref_target="ending the Iraq war",
        answer="ending the Iraq war",
    )
    x.loc[x.question_id == 7, "ref_is_policy"] = "no"
    x.loc[x.question_id == 8, "ref_topic_parent"] = "A06"
    assert policy_eligibility(x).sum() == 8
    camp = floor_cv(x).query("model=='camp-line'")
    assert camp.policy_eligible.tolist() == [True, True, False, False]
    assert camp.pred_sign.eq(3).all()
    x = x.rename(columns=lambda c: c.removeprefix("ref_") if c != "ref_target" else c)
    out = floor_cv(x.assign(policy_proposition="ending the Iraq war"))
    assert out.query("model=='camp-line'").pred_sign.tolist() == [1, 1, 3, 3]
