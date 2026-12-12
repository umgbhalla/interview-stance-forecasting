from pathlib import Path

import numpy as np
import pytest

from decode_predict.path_report import configs, metrics, synthetic
from decode_predict.paths import _forecast
from decode_predict.rolling import evaluate, fixture
from decode_predict.v1_run import paired


def test_missing_topics_get_text_only_and_no_spurious_history():
    rows = synthetic()
    fit = rows.iloc[:8].copy()
    valid = rows.iloc[8:12].copy()
    for frame in (fit, valid):
        frame.loc[
            frame.topic.eq("0"), ["topic", "ref_topic_parent", "ref_topic_leaf"]
        ] = "missing"
    block = _forecast(fit, valid, configs(Path("runs/paths")), {})
    missing = block.loc[block.prior_answers.eq(-1)]
    assert len(missing) == 2
    np.testing.assert_allclose(missing["P0.persistence"], missing["P0.prior"])
    _, _, cold = metrics(block.assign(p_neg=block["P0.prior"]))
    assert cold.loc[cold.prior == "unknown", "questions"].item() == 1
    assert cold.questions.sum() == 3


def test_paired_matches_pooled_score_and_rejects_dropped_rows():
    board, p, *_ = evaluate(fixture(), configs(Path("runs/paths")), {}, simulate=True)
    d = paired(p.sample(frac=1, random_state=42))
    scores = board[board.fold == "pooled"].set_index("path").log_loss
    for row in d[d.fold == "pooled"].itertuples():
        assert row.delta_log_loss == pytest.approx(
            scores[row.path] - scores["P0.persistence"]
        )
    with pytest.raises(KeyError):
        paired(p.iloc[1:])
