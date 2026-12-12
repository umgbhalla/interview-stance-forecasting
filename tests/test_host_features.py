import json

import numpy as np
import pandas as pd
import pytest

from decode_predict import host_features as hf


def test_only_host_words_reach_both_encoders(monkeypatch, tmp_path):
    frame = pd.DataFrame([{k: "FORBIDDEN" for k in hf.INPUT}])
    frame["masked_question"] = "What did you make?"

    def tag(root, model, prompt, fields):
        assert prompt == hf.PROMPT + json.dumps("What did you make?")
        return {**{k: v[0] for k, v in hf.TAGS.items()}, "q_controversy": False}

    def encode(texts):
        assert texts == ["What did you make?"]
        return [[1.0, 0.0]]

    monkeypatch.setattr(
        "decode_predict.transform.pilot.tag_review",
        lambda *a: {k: a[5](k) for k in a[2]},
    )
    monkeypatch.setattr(hf, "ask", tag)
    monkeypatch.setattr(hf, "embed", encode)
    features, _ = hf.extract_features(frame, tmp_path)
    assert features.q_length.tolist() == [4]
    assert set(features) == {"question_id", *hf.FIELDS, "q_embedding", "q_length"}
    for field in [
        "answer",
        "text",
        "quote",
        "stance",
        "question",
        "sign",
        "gold_stance",
        "topic_from_answer",
    ]:
        with pytest.raises(ValueError, match="schema"):
            hf.extract_features(frame.assign(**{field: "LEAK"}), tmp_path)


def test_exact_cosine_distinct_questions_and_strict_episodes():
    history = pd.DataFrame(
        {
            "question_id": ["a", "a", "b", "c", "d", "e", "f"],
            "episode_id": ["a", "a", "b", "c", "held", "e", "f"],
            "date": ["2020-01-01"] * 5 + ["2020-01-02", "2020-01-03"],
            "q_embedding": [[1, 0], [1, 0], [1, 1], [0, 100], [1, 0], [1, 0], [1, 0]],
            "sign": [-1, 1, -1, 1, 1, 1, 1],
        }
    )
    queries = pd.DataFrame(
        {
            "question_id": ["q", "z"],
            "episode_id": ["held", "z"],
            "date": ["2020-01-02", "2019-01-01"],
            "q_embedding": [[1, 0], [1, 0]],
        }
    )
    p = hf.knn_negativity(history, queries, k=2)
    assert p[0] == 0.75 and np.isnan(p[1])
    history.loc[4:, "sign"] = -1
    np.testing.assert_equal(p, hf.knn_negativity(history, queries, k=2))
    with pytest.raises(ValueError, match="schema"):
        hf.knn_negativity(history, queries.assign(answer="LEAK"))
    with pytest.raises(ValueError, match="schema"):
        hf.knn_negativity(history.assign(quote="LEAK"), queries)
    with pytest.raises(ValueError, match="Inconsistent"):
        hf.knn_negativity(history.assign(episode_id=list("abcdefg")), queries)


def test_screen_before_tagging(tmp_path):
    from hashlib import sha256

    raw = json.dumps({"train": ["t"], "held_out": ["h"]}).encode()
    (tmp_path / "splits.json").write_bytes(raw)
    cfg = {"split_sha256": sha256(raw).hexdigest()}
    inputs = pd.DataFrame(
        [
            {**dict.fromkeys(hf.INPUT, "x"), "episode_id": "t", "question_id": i}
            for i in ["a", "b"]
        ]
    )
    inputs.to_parquet(tmp_path / "host_inputs.parquet")
    inputs.assign(source_id=["1", "2"], answer="LEAK").to_parquet(
        tmp_path / "host_labels.parquet"
    )
    (tmp_path / "audit-eligible-train-host-v1.csv").write_text(
        "source_id,weight\nx,543\n"
    )
    with pytest.raises(ValueError, match="scope"):
        hf.screened_inputs(cfg, tmp_path, tmp_path)
    inputs.assign(source_id=["x", "y"], answer="LEAK").to_parquet(
        tmp_path / "host_labels.parquet"
    )
    assert hf.screened_inputs(cfg, tmp_path, tmp_path).question_id.tolist() == ["a"]
    inputs.assign(episode_id="h").to_parquet(tmp_path / "host_inputs.parquet")
    with pytest.raises(ValueError, match="frozen"):
        hf.screened_inputs(cfg, tmp_path, tmp_path)


def test_host_file_access_is_question_only(tmp_path, monkeypatch):
    from hashlib import sha256

    raw = json.dumps({"train": ["t"], "held_out": ["h"]}).encode()
    (tmp_path / "splits.json").write_bytes(raw)
    (tmp_path / "audit-eligible-train-host-v1.csv").write_text(
        "source_id,answer\nx,NEVER\n"
    )

    def read(path, columns=None):
        if path.name == "host_inputs.parquet":
            return pd.DataFrame([{**dict.fromkeys(hf.INPUT, "x"), "episode_id": "t"}])
        assert path.name == "host_labels.parquet"
        assert set(columns) == {
            "source_id",
            "question_id",
            "episode_id",
            "date",
            "attribution_method",
        }
        return pd.DataFrame([{**dict.fromkeys(columns, "x"), "episode_id": "t"}])

    monkeypatch.setattr(pd, "read_parquet", read)
    assert (
        len(
            hf.screened_inputs(
                {"split_sha256": sha256(raw).hexdigest()}, tmp_path, tmp_path
            )
        )
        == 1
    )


def test_outer_trace_restricts_neighbors_to_fit_prefix():
    from decode_predict.host_report import retrieval_cv

    rows = pd.DataFrame(
        {
            "episode_id": list("abcdefghijk"),
            "question_id": list("ABCDEFGHIJK"),
            "date": pd.date_range("2019-01-01", periods=11).strftime("%Y-%m-%d"),
            "q_embedding": [[1, 0]] * 11,
            "sign": [-1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        }
    )
    rows = rows.assign(stance=rows.sign, source_id=rows.question_id, weight=1.0)
    predictions, trace = retrieval_cv(rows)
    assert np.allclose(predictions.p_neg, 1.5 / 6.5)
    assert predictions.pred_sign.eq(1).all()
    changed = rows.copy()
    changed.loc[
        changed.question_id.isin(predictions.question_id), ["stance", "sign"]
    ] = -1
    other, _ = retrieval_cv(changed)
    np.testing.assert_equal(other.p_neg.to_numpy(), predictions.p_neg.to_numpy())
    assert trace.fold.nunique() == 3
    assert trace.groupby("question_id").neighbor.nunique().eq(5).all()
    assert (trace.neighbor_date <= trace.fit_end).all()
    assert (trace.fit_end < trace.date).all()
    assert trace.knn_negativity.eq(0.2).all()
    assert trace.loc[trace["rank"] == 1, "neighbor"].eq("A").all()


def test_reject_replaced_masked_text_before_any_encoder(tmp_path, monkeypatch):
    from decode_predict.host_report import check_host_file

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data/raw/demo"
    root.mkdir(parents=True)
    (tmp_path / "hosts").mkdir()
    subject = tmp_path / "demo.yaml"
    subject.write_text("subject: demo")
    (tmp_path / "hosts/demo.yaml").write_text("host_inputs_sha256: bad")
    (root / "host_inputs.parquet").write_bytes(b"replaced by answer")
    with pytest.raises(ValueError, match="reviewed masked questions"):
        check_host_file(subject)


def test_feature_join_rejects_answer_and_missing_ids(tmp_path):
    from decode_predict.host_report import features_for

    frame = pd.DataFrame(
        [
            {
                **dict.fromkeys(hf.FIELDS, "stub"),
                "question_id": "q",
                "q_embedding": [1, 0],
                "q_length": 3,
            }
        ]
    )
    path = tmp_path / "features.parquet"
    frame.assign(answer="LEAK").to_parquet(path)
    with pytest.raises(ValueError, match="schema"):
        features_for(frame, path)
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="IDs"):
        features_for(frame.assign(question_id="missing"), path)


def test_offline_host_report_without_answer_or_provider(tmp_path, monkeypatch):
    from hashlib import sha256

    import yaml

    from decode_predict import host_report
    from decode_predict.transform import model

    def forbidden(*args, **kwargs):
        pytest.fail("evaluation accessed a provider or encoder")

    monkeypatch.setattr(hf, "ask", forbidden)
    monkeypatch.setattr(hf, "embed", forbidden)
    monkeypatch.setattr(model, "client", forbidden)
    from decode_predict.tabular import tabpfn_checkpoint

    checkpoint = tabpfn_checkpoint().resolve()
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data/raw/demo"
    tables = tmp_path / "data/derived/demo"
    for folder in (root, tables, tmp_path / "audits"):
        folder.mkdir(parents=True)
    ids = list("abcdefghij")
    dates = pd.date_range("2010-01-01", periods=10, freq="90D").strftime("%Y-%m-%d")
    split = json.dumps({"train": ids, "held_out": ["future"]}).encode()
    digest = sha256(split).hexdigest()
    (tables / "splits.json").write_bytes(split)
    pd.DataFrame({"id": ids, "date": dates}).to_csv(
        tables / "manifest.csv", index=False
    )
    cfg = tmp_path / "demo.yaml"
    cfg.write_text(
        yaml.safe_dump({"subject": "demo", "name": "Demo", "split_sha256": digest})
    )
    (tmp_path / "audits/demo.yaml").write_text(
        yaml.safe_dump({"split_sha256": digest, "exclude_questions": {}})
    )
    q = pd.DataFrame(
        {
            "question_id": ids,
            "episode_id": ids,
            "date": dates,
            "attribution_method": "publisher_label",
        }
    )
    q.assign(topic="topic", target="work", masked_question="Which work?").to_parquet(
        root / "host_inputs.parquet"
    )
    y = np.arange(10) % 3 - 1
    q.assign(source_id=ids, sign=y, stance=y).to_parquet(tables / "host_labels.parquet")
    pd.DataFrame({"source_id": ids}).to_csv(
        tables / "audit-eligible-train-host-v1.csv", index=False
    )
    pd.DataFrame(
        {
            "question_id": ids,
            "request_key": hf.request_key(
                hf.BULK, hf.PROMPT + json.dumps("Which work?"), hf.FIELDS
            ),
        }
    ).to_csv(tables / "host_feature_receipts.csv", index=False)
    pd.DataFrame(
        {
            "question_id": ids,
            **{k: v[0] for k, v in hf.TAGS.items()},
            "q_controversy": False,
            "q_length": 2,
            "q_embedding": [[1, 0]] * 10,
        }
    ).to_parquet(tables / "host_features.parquet")
    (tmp_path / "hosts").mkdir()
    (tmp_path / "hosts/demo.yaml").write_text(
        "host_inputs_sha256: "
        + sha256((root / "host_inputs.parquet").read_bytes()).hexdigest()
    )
    # No sampling design is available at feature or prediction time.
    assert not (tables / "audit-design-train-host-v1.csv").exists()
    out = tmp_path / "report"
    host_report.build_report(cfg, out, checkpoint=checkpoint)
    text = (out / "README.md").read_text()
    assert "B1–B3 floor is unverified" in text
    assert "B6 prototype · hierarchical" in text
    assert "B3 · content" in text
    assert "C11 · B3 evidence checks" in text
    assert text.index("Sign macro-F1") < text.index("Secondary five-class")
    for track in ["publisher", "inclusive"]:
        scores = pd.read_csv(out / track / "scores.csv")
        camp = pd.read_csv(out / track / "camp-line.csv")
        assert camp.rung.eq("B2").all() and camp.pred_sign.eq(3).all()
        assert camp.p_neg.isna().all() and camp.abstention_reason.notna().all()
        assert (
            scores.loc[scores.model.isin(["chance", "train-prior"]), "rung"]
            .eq("B0")
            .all()
        )
        assert set(scores.model) == {
            "chance",
            "train-prior",
            "selected",
            "logistic",
            "content",
            "drift",
            "hierarchical",
            "last-stance",
            "long-run-mean",
            "ridge",
            "fft",
            "rulefit",
            "corels",
            "gosdt",
            "random-forest",
            "gbt",
            "tabpfn",
        }
        paths = pd.read_csv(out / track / "rule-paths.csv")
        assert paths.rule_path.str.contains("P\\(neg\\)").all()
        assert paths.groupby("question_id").model.nunique().eq(4).all()
        predictions = pd.read_csv(out / track / "predictions.csv")
        assert predictions.groupby("source_id").fold.nunique().eq(1).all()
        assert (
            predictions.groupby("question_id")
            .model.nunique()
            .eq(scores.model.nunique())
            .all()
        )
        assert set(camp.source_id) == set(predictions.source_id)
        assert predictions.date.gt(predictions.fit_end).all()
        assert scores.loc[scores.model == "drift", "rung"].eq("B6").all()
        assert scores.valid_draws.max() == 1000
        assert scores.loc[scores.model == "content", "rung"].eq("B3").all()
        assert scores.loc[scores.model == "logistic", "rung"].eq("Primary").all()
        evidence = pd.read_csv(out / track / "evidence.csv")
        assert len(evidence) == len(pd.read_csv(out / track / "neighbors.csv"))
        assert evidence.newest_support.notna().all()
        curves = pd.read_csv(out / track / "risk-coverage.csv")
        summary = pd.read_csv(out / track / "aurc.csv").set_index("model")
        assert set(summary.index) == set(scores.model)
        assert (out / track / "risk-coverage.png").is_file()
        np.testing.assert_allclose(
            curves.groupby("model").risk.mean(), summary.sort_index().aurc
        )


def test_all_historical_rows_stay_outside_candidate_scores():
    from decode_predict.host_report import REFERENCE
    from decode_predict.score import check_candidates

    for name in ["LLM ceiling (k=5)", "Leak probe (k=0)", "hybrid-tree"]:
        assert f"| {name} |" in REFERENCE
        with pytest.raises(ValueError):
            check_candidates([name])


def test_evidence_checks_cutoff_provenance_and_removal():
    from decode_predict.host_evidence import audit_links
    from decode_predict.host_report import retrieval_cv

    rows = pd.DataFrame(
        {
            "episode_id": list("abcdefghijk"),
            "question_id": list("ABCDEFGHIJK"),
            "date": pd.date_range("2019-01-01", periods=11).strftime("%Y-%m-%d"),
            "q_embedding": [[1, 0]] * 11,
            "sign": [-1] + [1] * 10,
        }
    )
    rows = rows.assign(stance=rows.sign, source_id=rows.question_id, weight=1.0)
    predictions, links = retrieval_cv(rows)
    audit = audit_links(rows, links, predictions)
    first = audit.query("neighbor=='A'")
    assert first.changed.all() and (first.without_neighbor < first.p_neg).all()
    assert first.source_ids.eq('["A"]').all()
    assert not audit.query("fold==3 and neighbor=='B'").changed.any()
    for bad in [
        links.assign(neighbor_date="2030-01-01"),
        links.assign(neighbor="absent"),
        links.iloc[1:],
    ]:
        with pytest.raises(ValueError, match="citation"):
            audit_links(rows, bad, predictions)
    with pytest.raises(ValueError, match="probability"):
        audit_links(rows, links, predictions.assign(p_neg=0))
