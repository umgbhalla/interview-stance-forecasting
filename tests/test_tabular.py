from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decode_predict.tabular import (
    FEATURES,
    MODELS,
    T2,
    TabularTwin,
    build_t2,
    tabpfn_checkpoint,
)


@pytest.fixture
def records():
    return pd.read_csv(Path(__file__).parent / "fixtures/tabular.csv")


@pytest.fixture
def questions():
    return pd.DataFrame(
        {"topic": ["t4", "new", "t0", "t4"], "date": "2030-01-01"}, index=[8, 7, 7, 1]
    )


def test_prior_only(records):
    table = build_t2(records)
    assert table.examples.loc[:4, list(FEATURES)].eq(0).all().all()
    assert table.examples.loc[11, list(FEATURES)].tolist() == pytest.approx(
        [1, 0, 0.4, 2, 5, 0.5]
    )
    changed = records.copy()
    changed.loc[11:, "stance"] = 2
    pd.testing.assert_frame_equal(
        table.examples.loc[:11, list(FEATURES)],
        build_t2(changed).examples.loc[:11, list(FEATURES)],
    )
    assert table.snapshots.recency.tolist() == [4, 3, 2, 1, 0]


@pytest.mark.parametrize("model", MODELS)
def test_predictions(model, records, questions):
    checkpoint = tabpfn_checkpoint() if model == "tabpfn" else None
    twin = TabularTwin(model, checkpoint=checkpoint)
    twin.fit(records)
    out = twin.predict(questions)
    assert len(out) == 4 and out[0] == out[3]
    if model == "last-stance":
        assert out == [2, None, -2, 2]
    elif model == "majority":
        assert out == [1] * 4
    else:
        assert all(type(v) is int and v in range(-2, 3) for v in out)
        assert out[0] > out[2]
        assert twin.predict(questions.assign(gold_stance=2, quote="ignored")) == out
    assert twin.predict(questions.iloc[:0]) == []


def test_hybrid(records, questions):
    table = build_t2(records)
    model = TabularTwin("tree", hybrid=True)
    with pytest.raises(KeyError):
        model.fit(table)

    # Only the synthetic external feature varies, proving the hook affects predictions.
    def augmented(frame):
        frame = frame[frame.topic.isin(["t0", "t4"])].copy()
        frame[list(FEATURES)] = 0
        return frame.assign(
            quote_stance=frame.topic.map({"t4": 2}).fillna(-2),
            axis_1=0,
            axis_2=1,
            missing_quote=False,
        )

    model.fit(T2(augmented(table.examples), augmented(table.snapshots)))
    assert model.predict(questions)[::2] == [2, -2]
    assert model.models[0].max_depth == 3


def test_invalid_refit_and_single_class(records, questions):
    twin = TabularTwin("tree")
    twin.fit(records.iloc[:1])
    assert twin.predict(questions) == [-2] * 4
    for invalid in [records[::-1], records.assign(stance=3), records.iloc[:0]]:
        with pytest.raises(ValueError):
            twin.fit(invalid)
        with pytest.raises(RuntimeError):
            twin.predict(questions)


def test_split_guard(records):
    twin = TabularTwin("majority")
    with pytest.raises(ValueError, match="train split"):
        twin.fit(records.assign(split="held-out"))
    table = build_t2(records)
    with pytest.raises(ValueError, match="train split"):
        twin.fit(T2(table.examples, table.snapshots.assign(split="held-out")))


def test_corels_default_only():
    from corels import CorelsClassifier

    x = np.array([[0], [1]] * 10, dtype=np.uint8)
    model = CorelsClassifier(max_card=1, verbosity=[])
    model.fit(x, np.array([0, 0] + [1] * 18))
    assert len(model.rl_.rules) == 1
    assert model.rl_.rules[0]["prediction"]
    assert model.predict(x).all()


def test_hybrid_prefix_and_fold_boundaries(monkeypatch):
    from decode_predict.tabular import HYBRID, HybridTwin

    t1 = pd.read_parquet("data/fixtures/t1.parquet")
    t3 = pd.read_parquet("data/fixtures/t3.parquet")
    t1.loc[4, "date"] = t1.date[3]
    t3.loc[t3.source_id == t1.source_id[4], "date"] = t1.date[3]
    train = t1.iloc[:6]
    twin = HybridTwin(t3)
    matrices = []
    matrix = twin._matrix

    def capture(frame):
        assert frame.missing_quote.dtype == bool
        assert frame.missing_quote.equals(frame.quote_stance.isna())
        matrices.append(frame[list(HYBRID)].to_numpy(dtype=float))
        return matrix(frame)

    monkeypatch.setattr(twin, "_matrix", capture)
    twin.fit(train)
    np.testing.assert_equal(
        matrices[0][:3], [[np.nan, 0, 0, 1], [np.nan, 1, 0, 1], [np.nan, 0, 1, 1]]
    )
    np.testing.assert_equal(matrices[0][3:5], [[1, 0, -2, 0]] * 2)
    np.testing.assert_equal(matrices[0][5], [-2, 0, 1, 0])
    q = pd.DataFrame(
        {
            "topic": ["new", "books"],
            "date": ["2024-01-01"] * 2,
            "quote": ["ignored"] * 2,
            "stance": [2, 2],
        },
        index=[3, 3],
    )
    assert len(twin.predict(q)) == 2
    np.testing.assert_equal(matrices[-1], [[np.nan, 0, 1, 1], [0.5, 0, 1, 0]])
    assert twin.quote_abstentions[-1]["reason"].startswith("No prior")
    twin.predict(q.assign(topic=["unseen", "unseen"]))
    assert twin.quote_abstentions[-1]["missing_inputs"] == 2
    with pytest.raises(ValueError, match="follow"):
        twin.predict(train)
    with pytest.raises(ValueError, match="train split"):
        HybridTwin(t3.assign(split="held-out")).fit(train)
    with pytest.raises(ValueError, match="T3 axes"):
        HybridTwin(t3.iloc[1:]).fit(train)


@pytest.mark.parametrize("model", ["tree", "random-forest"])
def test_missing_quote_with_neutral_and_invalid_inputs(model, records):
    t = build_t2(records)
    for frame in (t.examples, t.snapshots):
        frame["quote_stance"] = np.where(frame.topic.eq("t0"), np.nan, 1.0)
        frame["missing_quote"] = frame.quote_stance.isna()
        frame[["axis_1", "axis_2"]] = 0
    twin = TabularTwin(model, hybrid=True)
    twin.fit(t)
    x = twin._matrix(t.examples)
    column = twin.columns.index("quote_stance")
    if model == "tree":
        assert np.isnan(x[0, column])
    else:
        assert x[0, column] == 1
    assert x[0, twin.columns.index("missing_quote")] == 1
    with pytest.raises(ValueError, match="flag"):
        twin._matrix(t.examples.assign(missing_quote=False))
    with pytest.raises(ValueError, match="nonfinite"):
        twin._matrix(t.examples.assign(axis_2=np.nan))


def test_hybrid_freezes_extracted_stances_without_text_or_forecasts(
    tmp_path, monkeypatch
):
    from decode_predict.tabular import HybridTwin

    t1 = pd.read_parquet("data/fixtures/t1.parquet").iloc[:6].drop(columns="quote")
    t3 = pd.read_parquet("data/fixtures/t3.parquet").drop(columns="quote")
    t1 = t1.assign(topic="music", stance=[-2, -2, -1, 0, 1, 2], quote_stance=2)
    monkeypatch.chdir(tmp_path)
    twin = HybridTwin(t3)
    twin.fit(t1)
    # Last five have a neutral median. All six would give -0.5.
    assert twin.final.at["music", "quote_stance"] == 0
    assert not twin.final.at["music", "missing_quote"]
    questions = pd.DataFrame({"topic": ["music", "new"], "date": "2024-01-01"})
    expected = twin.predict(questions)

    def forbidden(*args, **kwargs):
        pytest.fail("prediction recomputed training features")

    monkeypatch.setattr(np, "median", forbidden)
    assert (
        twin.predict(questions.assign(quote="unused", quote_stance=-2, stance=-2))
        == expected
    )
    assert not (tmp_path / "runs" / "llm_cache").exists()
