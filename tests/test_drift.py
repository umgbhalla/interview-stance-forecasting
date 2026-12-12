import numpy as np
import pandas as pd
import pytest

from decode_predict.drift import DriftTwin


@pytest.fixture
def rows():
    return pd.DataFrame(
        {
            "episode_id": ["a", "a", "b", "c", "d"],
            "date": [
                "2020-01-01",
                "2020-01-01",
                "2020-01-02",
                "2020-01-02",
                "2020-01-03",
            ],
            "stance": [-2, -1, 1, -1, 2],
            "domain": ["politics", "politics", "film", "politics", "film"],
            "format": ["radio", "radio", "talk", "radio", "radio"],
        }
    )


def test_drift_prefix_decay_and_episode_mass(rows):
    model = DriftTwin(half_life_days=1)
    model.fit(rows)
    x = rows[["date", "episode_id"]]
    # Two negative statements in episode a jointly contribute half a vote after a day.
    expected = [1 / 3, 1 / 3, 1 / 2, 1 / 2, 1.25 / 2.75]
    np.testing.assert_allclose(model.predict_neg(x), expected)
    np.testing.assert_allclose(model.predict_proba(rows).sum(axis=1), 1)
    np.testing.assert_allclose(model.predict_stance_proba(rows).sum(axis=1), 1)
    for i in (2, 3, 4):
        prefix = DriftTwin(half_life_days=1)
        prefix.fit(rows[rows.date < rows.date[i]])
        np.testing.assert_allclose(
            prefix.predict_neg(rows.iloc[[i]]), model.predict_neg(rows)[i]
        )
    later = x.iloc[[0]].assign(date="2020-01-02")
    assert model.predict_neg(later)[0] == pytest.approx(1 / 3)
    assert model.predict_proba(rows.iloc[:0]).shape == (0, 3)


def test_domain_format_and_unseen_backoff(rows):
    model = DriftTwin()
    model.fit(rows)
    q = pd.DataFrame(
        {
            "date": "2020-01-04",
            "domain": ["politics", "film", "film", "unknown", None, "film"],
            "format": ["talk", "talk", "radio", "unknown", None, None],
        }
    )
    p = model.predict_neg(q)
    assert p[0] > p[1] and p[2] > p[1]
    assert p[3] == p[4] and p[1] < p[5]
    np.testing.assert_array_equal(
        p, model.predict_neg(q.assign(stance=-2, topic="other", quote="secret"))
    )
    assert p[4] == pytest.approx(model.predict_neg(q[["date"]])[0])


def test_reject_bad_rows(rows):
    model = DriftTwin()
    for invalid in (
        rows.assign(split="test"),
        rows.assign(episode_id="same"),
        rows.assign(stance=3),
        rows.assign(date=None),
    ):
        with pytest.raises(ValueError):
            model.fit(invalid)
    with pytest.raises(RuntimeError):
        model.predict_neg(rows)
    with pytest.raises(ValueError):
        DriftTwin(half_life_days=0)


def test_transform_cache_reuses_extraction_only(tmp_path, monkeypatch):
    import json

    from decode_predict.transform import model

    shared = tmp_path / "shared"
    monkeypatch.setenv("DP_LLM_CACHE", str(shared))
    monkeypatch.setattr(model, "client", lambda: pytest.fail("unexpected API request"))
    args = (model.BULK, "extract", {"topic": {"type": "string"}})
    key = model.request_key(*args) + ".json"
    old = tmp_path / "old" / "responses"
    old.mkdir(parents=True)
    (old / key).write_text(json.dumps({"topic": "film"}))
    assert model.ask(tmp_path / "old", *args) == {"topic": "film"}
    assert model.ask(tmp_path / "new", *args) == {"topic": "film"}
    assert (shared / "transforms" / "responses" / key).exists()


def test_hierarchical_challenger(rows):
    from decode_predict.negativity import HierarchicalNegativity

    model = HierarchicalNegativity(["q_controversy"])
    model.fit(rows.assign(q_controversy=[1, 1, 0, 1, 0]))
    q = pd.DataFrame(
        {
            "episode_id": ["new"] * 3,
            "date": "2021-01-01",
            "domain": ["film", "film", "politics"],
            "format": ["radio"] * 3,
            "q_controversy": [0, 1, 1],
        }
    )
    p = model.predict_neg(q)
    assert 0 < p[0] < p[1] < p[2] < 1
    np.testing.assert_allclose(p, model.predict_neg(q.assign(stance=-2)))
    for invalid in (q.assign(date="2020-01-03"), q.assign(episode_id="a")):
        with pytest.raises(ValueError):
            model.predict_neg(invalid)
    with pytest.raises(ValueError):
        HierarchicalNegativity(["stance"])


def test_probability_skill_and_episode_bootstrap():
    from decode_predict.score import negativity_scores

    q = pd.DataFrame({"episode_id": ["a", "a", "b"], "gold_stance": [-2, 0, 1]})
    scores = negativity_scores(q, {"drift": [0.5] * 3, "perfect": [1, 0, 0]})
    assert scores["drift"]["brier"] == 0.25
    assert scores["drift"]["log_loss_delta_ci"] == [0, 0]
    assert scores["perfect"]["brier_skill"] == 1
    np.testing.assert_allclose(scores["perfect"]["log_loss_delta_ci"], -np.log(2))
    with pytest.raises(ValueError):
        negativity_scores(q, {"drift": [np.nan] * 3})


def test_tag_usage_and_cache_hit(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from decode_predict.transform import model

    monkeypatch.setenv("DP_LLM_CACHE", str(tmp_path))
    msg = SimpleNamespace(
        model=model.BULK,
        stop_reason="end_turn",
        usage=SimpleNamespace(
            model_dump=lambda mode: {"input_tokens": 12, "output_tokens": 4}
        ),
        content=[SimpleNamespace(type="text", text='{"domain":"film"}')],
    )
    monkeypatch.setattr(
        model,
        "client",
        lambda: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg)),
    )
    args = (model.BULK, "Tag the masked question", {"domain": {"type": "string"}})
    assert model.ask(tmp_path / "subject", *args) == {"domain": "film"}
    key = model.request_key(*args) + ".json"
    usage = json.loads((tmp_path / "transforms" / "usage" / key).read_text())
    assert usage["input_tokens"] == 12 and usage["output_tokens"] == 4
    monkeypatch.setattr(
        model, "client", lambda: pytest.fail("unexpected second request")
    )
    assert model.ask(tmp_path / "another", *args) == {"domain": "film"}


def test_c9_rungs_cover_candidates_and_keep_c10_separate():
    from decode_predict.ladder import RUNGS, label
    from decode_predict.score import negativity_scores, scoreboard
    from decode_predict.tabular import MODELS

    q = pd.DataFrame(
        {
            "question_id": ["q"],
            "episode_id": ["e"],
            "gold_stance": [1],
            "topic": ["film"],
            "covered": [True],
        }
    )
    rows = scoreboard(q, {m: [1] for m in (*MODELS, "content", "hybrid-tree", "drift")})
    assert all(row["rung"] in {"B1", "B3", "B4", "B5"} for row in rows)
    assert RUNGS["majority"] == RUNGS["drift"] == "B1"
    assert RUNGS["content"] == "B3"
    assert RUNGS["hybrid-tree"] == "B4"
    assert RUNGS["tabpfn"] == "B5"
    scores = negativity_scores(q, {"drift": [0.25], "hierarchical": [0.2]})
    assert scores["drift"]["rung"] == "B1"
    assert scores["hierarchical"]["rung"] == "B6"
    assert "prototype" in label("hierarchical")
    assert not {"llm", "llm-prior"}.intersection(RUNGS)
