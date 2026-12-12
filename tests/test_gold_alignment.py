import pandas as pd
import pytest

from decode_predict.gold_alignment import CLAIM, RATING, compare, project_gold

PARENTS = {"E01.1": "E01", "E01.2": "E01"}


def fixture():
    passages = pd.Series({f"s{i}": "episode" for i in range(100)})
    rows = []
    links = []
    for i, key in enumerate(passages.index):
        count = 2 if i < 20 else int(i < 38)
        for n in range(1, count + 1):
            rows.append(
                (
                    key,
                    "episode",
                    n,
                    "E01.1",
                    "E01",
                    "yes" if n == 1 else "no",
                    0 if n == 2 else -1,
                )
            )
            links.append((key, "episode", n, "film", f"dimension {n}", "sign", 1))
        if not count:
            rows.append((key, "episode", None, None, None, None, None))
    return (
        pd.DataFrame(
            rows,
            columns=[
                "source_id",
                "episode_id",
                "stance_n",
                "ref_topic_leaf",
                "ref_topic_parent",
                "on_question_target",
                "sign",
            ],
        ),
        pd.DataFrame(
            links,
            columns=[
                "source_id",
                "episode_id",
                "stance_n",
                "target",
                "dimension",
                "scale",
                "polarity",
            ],
        ),
        passages,
    )


def test_full_denominator_and_disjoint_claim_queue():
    grades, links, passages = fixture()
    gold = project_gold(grades, links.iloc[:-1], passages, PARENTS)
    assert len(gold) == 120 and gold.claim_id.nunique() == 2
    accepted = gold.iloc[[0, 3]][RATING].copy()
    accepted.loc[3, "topic_code"] = "E01.2"
    queue = gold.iloc[[1]][CLAIM]
    raters = gold.iloc[[0, 1, 3]][RATING]
    ledger, stats = compare(
        gold, accepted, queue, parents=PARENTS, raters=(raters, raters.iloc[::-1])
    )
    assert stats["no_stance"] == 62 and stats["stances"] == 58 and stats["rows"] == 120
    assert stats["matched"] == 2 and stats["missed"] == 56
    assert stats["sign_recovery"] == 2 / 58 and stats["leaf_recovery"] == 1 / 58
    assert stats["parent_recovery"] == 2 / 58 and stats["unresolved"] == 1
    assert stats["queued_gold"] == 1 and stats["review_queue"] == 1
    assert stats["paired"] == 3 and stats["sign_alpha"] == 1
    assert ledger.iloc[1].queued and pd.isna(ledger.iloc[1].pred_sign)
    assert ledger.iloc[3].pred_sign == 0 and ledger.iloc[3].on_question_target == "no"
    assert ledger[ledger.stance_n.isna()].pred_sign.isna().all()


def test_no_automatic_matching_or_zero_imputation():
    grades, links, passages = fixture()
    gold = project_gold(grades, links.iloc[:0], passages, PARENTS)
    approved = project_gold(grades, links, passages, PARENTS).iloc[:1][RATING]
    ledger, stats = compare(gold, approved, approved.iloc[:0], parents=PARENTS)
    assert stats["unmatched_outputs"] == 1 and stats["missed"] == 58
    assert ledger.pred_sign.isna().all()


def test_invalid_links_and_out_of_scope_rows():
    grades, links, passages = fixture()
    for bad in [
        links.assign(stance_n=1),
        links.assign(dimension="same"),
        links.assign(reference_only=True),
        links.assign(claim_id="bad"),
        links.assign(episode_id="other"),
        links.drop(columns="stance_n"),
    ]:
        with pytest.raises(ValueError):
            project_gold(grades, bad, passages, PARENTS)
    gold = project_gold(grades, links, passages, PARENTS)
    accepted = gold.iloc[:1][RATING]
    for bad in [
        accepted,
        accepted.assign(source_id="not-dev"),
        accepted.assign(claim_id="fake"),
    ]:
        with pytest.raises(ValueError):
            compare(gold, accepted, bad, parents=PARENTS)
