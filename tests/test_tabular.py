import os
from pathlib import Path

import pandas as pd
import pytest

from decode_predict.tabular import FEATURES, MODELS, T2, TabularTwin, build_t2


@pytest.fixture
def records():
    return pd.read_csv(Path(__file__).parent / "fixtures/tabular.csv")


@pytest.fixture
def questions():
    return pd.DataFrame({"topic": ["t4", "new", "t0", "t4"]}, index=[8, 7, 7, 1])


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
    checkpoint = os.getenv("DP_TABPFN_CHECKPOINT")
    if model in {"corels", "gosdt", "fft", "rulefit", "tabpfn"} and not checkpoint:
        pytest.skip("run scripts/test-tabular.sh for the full optional backend suite")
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
            quote_stance=frame.topic.map({"t4": 2}).fillna(-2), axis_1=0, axis_2=1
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
