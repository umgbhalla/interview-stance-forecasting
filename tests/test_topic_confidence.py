import pandas as pd
import pytest

from decode_predict.topic_confidence import confidence, gold_matches, summarize


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ((8, 4, 2, 4, 5), "confident"),
        ((8, 4, 2, 0, 0), "thin"),
        ((8, 4, 2, 3, 4), "thin"),
        ((7, 4, 2, 1, 1), "thin"),
        ((8, 3, 2, 1, 1), "thin"),
        ((8, 4, 1, 1, 1), "thin"),
        ((3, 1, 1, 0, 0), "thin"),
        ((2, 2, 1, 0, 0), "thin"),
        ((2, 1, 1, 0, 0), "unusable"),
    ],
)
def test_boundaries(counts, expected):
    assert confidence(*counts) == expected


def sample():
    bank = pd.DataFrame(
        {
            "id": ["E01", "E01.1", "E02"],
            "parent": [None, "E01", None],
            "label": ["work", "quality", "craft"],
        }
    )
    rows = pd.DataFrame(
        {
            "source_id": list("abcdefghi"),
            "question_id": ["q1", "q1", "q2", "q2", "q3", "q3", "q4", "q4", "q5"],
            "episode_id": list("112233445"),
            "date": ["2001-01-01"] * 4 + ["2002-01-01"] * 5,
            "sign": [1] * 8 + [-1],
            "ref_topic_parent": "E01",
            "ref_topic_leaf": ["E01.1"] * 7 + ["E01", "E01"],
            "retained": [True] * 8 + [False],
            "eligible_r6": [True] * 6 + [False] * 3,
        }
    )
    hosts = rows.drop_duplicates("question_id")
    proxy = pd.DataFrame({"source_id": ["a", "b"], "human_sign": [1, None]})
    return bank, rows, hosts, proxy


def test_no_parent_duplication_and_separate_audit_denominators():
    bank, rows, hosts, proxy = sample()
    out = summarize(bank, rows, hosts, proxy).set_index("code")
    parent = out.loc["E01"]
    assert (parent.inventory_records, parent.records, parent.eligible_records) == (
        9,
        8,
        6,
    )
    assert (parent.negative, parent.positive, parent.host_reasks) == (0, 8, 4)
    assert (
        parent.proxy_n == 1
        and parent.bin == "confident"
        and parent.eligible_bin == "thin"
    )
    assert out.loc["E01.1", "records"] == 7 and out.loc["E02", "bin"] == "unusable"
    gold = pd.DataFrame({"source_id": ["c"], "human_sign": [-1]})
    p = summarize(bank, rows, hosts, proxy, gold=gold).iloc[0]
    assert p.basis == "gold100" and p.bin == "thin" and p.proxy_matches == 1
    with pytest.raises(ValueError, match="audit"):
        summarize(bank, rows, hosts, proxy, gold=gold.assign(source_id="outside"))


def test_item_reverses_sign_not_agreement():
    args = sample()
    links = pd.DataFrame(
        {"item_id": "story", "source_id": ["a", "b", "c"], "polarity": [-1, 1, 1]}
    )
    item = summarize(*args, claims=links).iloc[-1]
    assert item.kind == "claim" and item.host_reasks == 1
    assert item.negative == 1 and item.positive == 2 and item.proxy_matches == 1
    with pytest.raises(ValueError, match="links"):
        summarize(*args, claims=pd.concat([links, links]))


def test_turn_offsets_and_multiple_stances_must_match_without_sign():
    rows = sample()[1].iloc[:1].assign(source_id="1:4:82", quote="The old story.")
    grades = rows.assign(
        source_id="1:4:0", evidence_span="I like the old story", sign=-1, gradable="yes"
    )
    other = grades.assign(evidence_span="other material", sign=1)
    result = gold_matches(rows, pd.concat([other, grades]))
    assert result.source_id.tolist() == ["1:4:82"] and result.human_sign.tolist() == [
        -1
    ]
    assert gold_matches(rows, pd.concat([grades, grades])).empty
    assert gold_matches(rows, grades.assign(question_id="other")).empty
