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
    from decode_predict.transform.model import BULK, CHECK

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
    probe = pd.DataFrame(
        {"topic": ["test", "test"], "model": [BULK, CHECK], "guess": [1, 2]}
    )

    def predict(fit, valid, *args):
        assert fit.date.max() < valid.date.min()
        return valid.rename(columns={"stance": "gold_stance"}), {
            "test": [None] * len(valid)
        }

    monkeypatch.setattr(cv, "predict_fold", predict)
    q, p = cv.evaluate(manifest, split, t, t, t, probe, {})
    assert p["test"] == [None] * 6
    assert q.leaked.tolist() == [True, False, True, True, False, False]
    assert q.fold.tolist() == [1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="Outside"):
        cv.evaluate(manifest, split, t, t, t.assign(episode_id="future"), probe, {})


def test_axis_map_excludes_future_signals():
    from decode_predict.cv import axis_map

    fit = pd.DataFrame({"source_id": ["a", "b"], "topic": ["x", "y"]})
    t3 = pd.DataFrame(
        {
            "source_id": list("aabbcc"),
            "axis": [1, 2] * 3,
            "position": [0, -1, 1, -1, 2, 0],
        }
    )
    assert axis_map(fit, t3).to_dict("records") == [{"topic": "x", "axis": 2}]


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
    q = pd.DataFrame(
        {"haiku_hit": [True], "sonnet_hit": [True], "leaked": [True], "gold_stance": 1}
    )
    result = quality({"topics": ["x", "y"]}, train, t1, audit, [("a", BULK)], q)
    assert result["paired"] == result["topic_agreement"] == result["span_failures"] == 1
    assert result["joint_agreement"] == result["stance_agreement"] == 0
    assert result["other_share"] == 2 / 3
    assert result["topics"]["y"] == 0
    assert result["either_hits"] == 1


def test_cv_report(tmp_path, monkeypatch):
    import json

    from decode_predict import cv
    from decode_predict.report import train_report
    from decode_predict.transform.model import BULK, CHECK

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
    pd.DataFrame(
        {"model": [BULK, CHECK], "topic": "other", "guess": [1, -1]}
    ).to_parquet(tmp_path / "probe.parquet")
    t.assign(model=BULK, sonnet_topic="other", sonnet_stance=1).to_csv(
        tmp_path / "audit.csv", index=False
    )

    def predict(fit, valid, *args):
        q = valid.rename(columns={"source_id": "question_id", "stance": "gold_stance"})
        log, fold = args[-2:]
        if fold == 1:
            log.append({"fold": fold, "stage": "predict", "missing_inputs": len(valid)})
        return q.assign(covered=True), {"majority": [1] * len(valid)}

    monkeypatch.setattr(cv, "predict_fold", predict)
    cfg = {"name": "Fixture", "subject": "fixture", "split_sha256": "abc", "topics": []}
    split = {"train": list("abcdefghi"), "held_out": ["future"]}
    train_report(cfg, tmp_path, tmp_path, split, manifest, [], tmp_path)
    card = json.loads((tmp_path / "publisher" / "scorecard.json").read_text())
    assert card["rows"][0]["accuracy"] == 1
    assert card["quality"]["either_hits"] == 6
    assert card["quality"]["hybrid_missing"][1]["missing_llm"] == 2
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
            "llm_abstention_reason": [None, "no evidence"],
        }
    )
    log = abstention_log(q, {"llm": [0, None]})
    assert log.to_dict("records") == [
        {
            "fold": 1,
            "question_id": "b",
            "topic": "x",
            "twin": "llm",
            "reason": "no evidence",
        }
    ]
    with pytest.raises(ValueError, match="reason"):
        abstention_log(q, {"llm": [0, 0]})
    with pytest.raises(ValueError, match="reason"):
        abstention_log(q, {"unlogged": [None, 0]})
