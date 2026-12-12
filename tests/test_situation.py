import numpy as np
import pandas as pd
import pytest

from decode_predict.peer_scope import pairs, scope
from decode_predict.situation import (
    ORDER,
    choose,
    features,
    predict,
    scores,
    signature_cv,
)


def sample():
    ids = list("abcdefghijk")
    n = len(ids)
    rows = pd.DataFrame(
        {
            "episode_id": ids,
            "question_id": ids,
            "source_id": ids,
            "date": pd.date_range("2000-01-01", periods=n).strftime("%Y-%m-%d"),
            "attribution_method": "publisher_label",
            "ref_is_policy": False,
            "topic": ["E01", "E02"] * 5 + ["E01"],
            "q_length": 3,
            "q_embedding": [[1.0, 0.0], [0.0, 1.0]] * 5 + [[1.0, 0.0]],
            "sign": [-1, 1] * 5 + [-1],
            "weight": 1.0,
        }
    )
    situation = pd.DataFrame(
        {
            "episode_id": ids,
            "medium": "talk",
            "occasion": "press-tour",
            "promotional": "yes",
            "host_stance_prior": "neutral",
            "initiated_by": "outlet_initiated",
        }
    )
    return (
        rows.assign(stance=rows.sign),
        situation,
        pd.DataFrame({"episode_id": ids, "tour_id": ids}),
    )


def test_only_named_cells_and_causal_forecasts():
    rows, context, _ = sample()
    x = rows.merge(context, on="episode_id")
    fit, test = x.iloc[:6], x.iloc[6:]
    (_, main, _), (_, full, _) = features(fit, test)
    np.testing.assert_allclose(full[:, : main.shape[1]], main)
    assert not full[:, main.shape[1] :].any()
    before = predict(fit, test)
    after = predict(fit, test.assign(sign=0, stance=0, answer="forbidden"))
    assert set(before) == set(ORDER)
    for key in ORDER:
        np.testing.assert_allclose(before[key], after[key])
    with pytest.raises(ValueError, match="overlapping"):
        predict(fit, x)
    cold = predict(x.iloc[:0], test)
    assert all(np.allclose(p, 1 / 3) for p in cold.values())
    assert np.allclose(predict(fit.assign(sign=1), test)["interaction-1.0"], 0.5 / 7)


def test_no_cross_mode_history_or_mixed_attribution():
    rows, context, tours = sample()
    context = context.rename(columns={"episode_id": "appearance_id"})
    context.loc[context.appearance_id == "k", "medium"] = "print"
    rows.loc[rows.episode_id == "j", "attribution_method"] = "caption_excerpt"
    out = signature_cv(rows, context, tours)
    assert "j" not in out.episode_id.tolist()
    assert out.groupby("source_id").model.nunique().eq(5).all()
    assert (out.dropna(subset=["fit_end"]).eval("date > fit_end")).all()
    assert out.loc[out.episode_id == "k", "p_neg"].eq(1 / 3).all()
    result = scores(out)
    assert result.loc[result["mode"] == "print", "low_B1"].isna().all()
    assert result.loc[result.model == "B3", "delta_B3"].eq(0).all()
    with pytest.raises(ValueError, match="incomplete"):
        signature_cv(rows, context.iloc[1:], tours)


def test_one_se_simplest_and_sparse_fallback():
    assert choose(pd.DataFrame())["selected"] == "long-run-mean"
    inner = pd.DataFrame(
        {"episode_id": ["a", "b"], "sign": [1, 1], **{k: [0.6, 0.6] for k in ORDER}}
    )
    inner["interaction-1.0"] = [0.01, 0.01]
    assert choose(inner)["selected"] == "interaction-1.0"
    inner["interaction-1.0"] = [0.6, 0.6]
    assert choose(inner)["selected"] == "long-run-mean"


def test_peer_screen_requires_same_host_and_nonclip_named_response(tmp_path, capsys):
    import json

    doc = {
        "id": "1",
        "date": "2004-7-1",
        "program": "CNN LARRY KING LIVE",
        "speaker": ["KING", "BEN AFFLECK, ACTOR", "KING", "OTHER PERSON, GUEST"],
        "utt": ["What advice for Kerry?", "Yes", "What advice for Kerry?", "No"],
    }
    assert ("BEN AFFLECK", "LARRY KING", "cue", "kerry-performance-advice") in set(
        pairs(doc)
    )
    assert not list(pairs(dict(doc, program="Unrelated")))
    clip = dict(doc, utt=["BEGIN VIDEO CLIP Kerry?", "Yes", "Do you agree?", "Kerry"])
    assert not list(pairs(clip))
    path = tmp_path / "train.json"
    path.write_text(
        "\n".join(map(json.dumps, [doc, doc, dict(doc, id="2", date="2025-04-17")]))
    )
    scope([path])
    output = capsys.readouterr().out
    assert "cue distinct overlaps {1: 1}" in output and "'dated': 1" in output


def test_exact_mode_comparison_only_with_aligned_verified_train_items():
    from decode_predict.situation import mode_checks

    links = pd.DataFrame(
        {
            "item_id": "a",
            "appearance_id": range(8),
            "split": "train",
            "match": "SAME_ITEM",
            "sign": 1,
            "polarity": [1] * 4 + [-1] * 4,
            "medium": ["talk"] * 4 + ["print_qa"] * 4,
        }
    )
    result = mode_checks(pd.concat([links, links]), "medium")
    assert result.p_exact.iloc[0] == pytest.approx(2 / 70)
    assert mode_checks(links.iloc[:4], "medium").empty
    with pytest.raises(ValueError, match="verified TRAIN"):
        mode_checks(links.assign(split="test"), "medium")
