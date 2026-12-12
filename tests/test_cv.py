import csv

import pandas as pd
import pytest

from decode_predict.cv import folds
from decode_predict.ingest import frozen_ingest
from decode_predict.split import freeze


def test_frozen_ingest(tmp_path, monkeypatch):
    manifest = [
        {"id": str(i), "date": f"2020-01-0{i}", "source": "caption", "sha256": str(i)}
        for i in range(1, 6)
    ]
    with (tmp_path / "manifest.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=manifest[0])
        w.writeheader()
        w.writerows(manifest)
    _, digest = freeze(manifest, tmp_path / "splits.json")

    def ingest(root, cfg):
        assert cfg["sources"] == manifest[:-1]
        return manifest[:-1], []

    monkeypatch.setattr("decode_predict.ingest.ingest", ingest)
    cfg = {"sources": manifest, "split_sha256": digest}
    assert frozen_ingest(None, tmp_path, cfg)[2]["held_out"] == ["5"]
    with pytest.raises(ValueError, match="checksum"):
        frozen_ingest(None, tmp_path, dict(cfg, split_sha256="bad"))


def test_expanding_folds_keep_whole_dates():
    t = pd.DataFrame({"date": list("aabccdefgh")})
    windows = list(folds(t, t.date))
    assert [len(train) for train, _ in windows] == [3, 6, 8]
    for train, valid in windows:
        assert train.date.max() < valid.date.min()
    assert pd.concat([v for _, v in windows]).date.tolist() == list("ccdefgh")
    with pytest.raises(ValueError):
        list(folds(t, list("abcdefg")))


def test_train_evaluation(monkeypatch):
    from decode_predict import cv

    manifest = [{"id": k, "date": k} for k in "abcdefgh"]
    split = {"train": list("abcdefgh"), "held_out": ["future"]}
    t = pd.DataFrame(
        {
            "episode_id": split["train"],
            "date": split["train"],
            "topic": "test",
            "stance": [-1, 0, 1, 0, 1, 2, -1, 0],
        }
    )

    def predict(fit, valid, *args):
        assert fit.date.max() < valid.date.min()
        return valid.rename(columns={"stance": "gold_stance"}), {
            "test": [None] * len(valid)
        }

    monkeypatch.setattr(cv, "predict_fold", predict)
    q, p = cv.evaluate(manifest, split, t, t, t)
    assert p["test"] == [None] * 6
    assert "leaked" not in q
    assert q.fold.tolist() == [1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="Outside"):
        cv.evaluate(manifest, split, t, t, t.assign(episode_id="future"))


def test_quality_excludes_sonnet_retries_from_agreement():
    from decode_predict.report import quality
    from decode_predict.transform.model import BULK, CHECK

    train = [{"source": "publisher_label"}, {"source": "caption_excerpt"}]
    t1 = pd.DataFrame(
        {"episode_id": ["a", "a", "b"], "topic": ["other", "other", "x"], "stance": 1}
    )
    audit = t1.assign(
        model=[BULK, CHECK, BULK],
        stance=1,
        sonnet_topic=t1.topic,
        sonnet_stance=[0, 1, None],
    )
    q = pd.DataFrame({"gold_stance": [1]})
    result = quality({"topics": ["x", "y"]}, train, t1, audit, [("a", BULK)], q)
    assert result["paired"] == result["topic_agreement"] == result["span_failures"] == 1
    assert result["joint_agreement"] == result["stance_agreement"] == 0
    assert result["other_share"] == 2 / 3
    assert result["topics"]["y"] == 0


def test_cv_report(tmp_path, monkeypatch):
    import json

    from decode_predict import cv
    from decode_predict.report import train_report
    from decode_predict.transform.model import BULK

    manifest = [{"id": k, "date": k, "source": "publisher_label"} for k in "abcdefgh"]
    manifest.append({"id": "i", "date": "i", "source": "caption_excerpt"})
    t = pd.DataFrame(
        {
            "episode_id": list("abcdefghi"),
            "date": list("abcdefghi"),
            "source_id": list("abcdefghi"),
            "topic": "other",
            "stance": 1,
        }
    )
    for name in ["t1", "t3", "t4"]:
        t.to_parquet(tmp_path / f"{name}.parquet")
    t.assign(model=BULK, sonnet_topic="other", sonnet_stance=1).to_csv(
        tmp_path / "audit.csv", index=False
    )

    def predict(fit, valid, *args):
        q = valid.rename(columns={"source_id": "question_id", "stance": "gold_stance"})
        log, fold = args[-2:]
        if fold == 1:
            log.append({"fold": fold, "stage": "predict", "missing_inputs": len(valid)})
        return q.assign(covered=True, drift_p_neg=0.2, hierarchical_p_neg=0.3), {
            "drift": [1] * len(valid)
        }

    monkeypatch.setattr(cv, "predict_fold", predict)
    cfg = {"name": "Fixture", "subject": "fixture", "split_sha256": "abc", "topics": []}
    split = {"train": list("abcdefghi"), "held_out": ["future"]}
    train_report(cfg, tmp_path, tmp_path, split, manifest, [], tmp_path)
    card = json.loads((tmp_path / "publisher" / "scorecard.json").read_text())
    assert card["rows"][0]["accuracy"] == 1
    assert card["negativity"]["drift"]["brier_skill"] == 0
    assert "either_hits" not in card["quality"]
    assert card["quality"]["hybrid_missing"][1]["missing_quote"] == 2
    assert (
        "2 of 6 validation inputs" in (tmp_path / "publisher" / "README.md").read_text()
    )
    assert (tmp_path / "publisher" / "predictions.csv").read_text().count("\n") == 7
    inclusive = json.loads((tmp_path / "inclusive" / "scorecard.json").read_text())
    assert inclusive["quality"]["records"] == 9
    assert card["quality"]["records"] == 8
    assert card["quality"]["train_stances"] == {
        "-2": 0,
        "-1": 0,
        "0": 0,
        "1": 8,
        "2": 0,
    }
    assert card["rows"][0]["macro_f1_delta_ci"] == [0, 0]
    assert (
        "i"
        not in pd.read_csv(
            tmp_path / "publisher" / "predictions.csv"
        ).episode_id.tolist()
    )
    assert (
        "i"
        in pd.read_csv(tmp_path / "inclusive" / "predictions.csv").episode_id.tolist()
    )
    assert "Data quality" in (tmp_path / "README.md").read_text()


def test_abstention_log_distinguishes_balanced_from_missing():
    from decode_predict.report import abstention_log

    q = pd.DataFrame(
        {
            "question_id": ["a", "b"],
            "topic": "x",
            "fold": 1,
            "content_abstention_reason": [None, "no evidence"],
        }
    )
    log = abstention_log(q, {"content": [0, None]})
    assert log.to_dict("records") == [
        {
            "fold": 1,
            "question_id": "b",
            "topic": "x",
            "twin": "content",
            "reason": "no evidence",
        }
    ]
    with pytest.raises(ValueError, match="reason"):
        abstention_log(q, {"content": [0, 0]})
    with pytest.raises(ValueError, match="reason"):
        abstention_log(q, {"unlogged": [None, 0]})


@pytest.mark.parametrize(
    "name",
    [
        "llm",
        "llm-prior",
        "LLM ceiling",
        "leak probe",
        "LLM ceiling (k=5)",
        "Leak probe (k=0)",
        "LLMTwin(k=5)",
        "LLMTwin k=0",
        "llm_ceiling",
        "leak-probe",
    ],
)
def test_historical_references_cannot_be_ranked(name):
    from decode_predict.score import negativity_scores, scoreboard

    q = pd.DataFrame(
        {
            "question_id": ["one"],
            "gold_stance": [1],
            "topic": ["books"],
            "covered": [True],
        }
    )
    with pytest.raises(ValueError, match="references"):
        scoreboard(q, {name: [1]})
    with pytest.raises(ValueError, match="references"):
        negativity_scores(q.assign(episode_id="e"), {"drift": [0.5], name: [0.5]})


def test_fold_without_provider_or_cache(tmp_path, monkeypatch):
    from decode_predict import content, cv, tabular
    from decode_predict.transform import model

    def forbidden(*args, **kwargs):
        pytest.fail("provider used during prediction or scoring")

    monkeypatch.setattr(model, "client", forbidden)
    monkeypatch.setattr(model, "ask", forbidden)
    monkeypatch.setattr(tabular, "MODELS", ("majority", "last-stance", "tree"))
    encoder = lambda texts: [[len(t), 1] for t in texts]
    original = content.ContentTwin
    monkeypatch.setattr(content, "ContentTwin", lambda: original(encoder))
    t1, t3, t4 = [
        pd.read_parquet(f"data/fixtures/{name}.parquet") for name in ("t1", "t3", "t4")
    ]
    monkeypatch.chdir(tmp_path)
    details, answers = cv.predict_fold(t1.iloc[:8], t1.iloc[8:], t3, t4, [], 1)
    assert set(answers) == {
        "content",
        "drift",
        "majority",
        "last-stance",
        "tree",
        "hybrid-tree",
    }
    assert details.drift_p_neg.between(0, 1).all()
    assert all(len(values) == len(details) for values in answers.values())
    assert not (tmp_path / "runs" / "llm_cache").exists()
