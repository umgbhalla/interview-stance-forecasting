import numpy as np
import pandas as pd
import pytest

from decode_predict.tabular import MODELS
from decode_predict.tabular_cv import paired_scores, write_comparison


def test_paired_intervals_and_macro():
    y = np.array([1, 1, -1, -1])
    baseline = np.ones(4, dtype=int)
    answers = {"drift": baseline, "copy": baseline.copy(), "perfect": y}
    scores = paired_scores(y, answers).set_index("twin")
    assert (
        scores.loc["copy", "macro_f1_low"] == scores.loc["copy", "macro_f1_high"] == 0
    )
    assert scores.loc["perfect", "macro_f1_delta"] == pytest.approx(2 / 3)
    assert scores.loc["perfect", "accuracy_delta"] == 0.5
    assert scores.loc["perfect", "accuracy_low"] == 0
    assert scores.loc["perfect", "accuracy_high"] == 1


def test_topic_accuracy_and_abstention_reasons(tmp_path):
    q = pd.DataFrame(
        {
            "question_id": ["a", "b", "c"],
            "topic": ["music", "books", "books"],
            "covered": [False, True, True],
            "gold_stance": [-1, 1, -1],
            "fold": [1, 2, 2],
        },
        index=[3, 1, 3],
    )
    p = {name: [1, 1, 1] for name in (*MODELS, "hybrid-tree", "drift")}
    p["last-stance"] = [None, 1, -1]
    scores = write_comparison(q, p, tmp_path).set_index("twin")
    assert scores.loc["last-stance", "abstentions"] == 1
    assert scores.loc["last-stance", "accuracy"] == pytest.approx(2 / 3)
    topic = pd.read_csv(tmp_path / "tabular-topics.csv", index_col=0)
    assert topic.loc["books", "majority"] == 0.5
    assert topic.loc["books", "last-stance"] == 1
    assert "**100.0%**" in (tmp_path / "tabular.md").read_text()
    log = pd.read_csv(tmp_path / "tabular-abstentions.csv")
    assert log.question_id.tolist() == ["a"]
    assert log.reason.item().startswith("No prior training stance")
    p["tree"] = [1, None, 1]
    with pytest.raises(ValueError, match="Unexplained"):
        write_comparison(q, p, tmp_path)


@pytest.mark.parametrize("reference", ["llm", "llm-prior", "LLM ceiling", "Leak probe"])
def test_tabular_deltas_exclude_historical_forecasts(reference):
    y = np.array([1, -1])
    with pytest.raises(ValueError, match="Historical LLM"):
        paired_scores(y, {"majority": y, reference: y})
