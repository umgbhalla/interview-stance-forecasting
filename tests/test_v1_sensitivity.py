from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decode_predict.path_report import configs
from decode_predict.rolling import evaluate_v1, fixture

SPECS = configs(Path("runs/paths"))


def test_confidence_is_post_fit_only():
    x = fixture()
    x["confidence"] = np.where(
        x.source_id.str.endswith(("-1", "-1-0")), "weak", "strong"
    )
    scores, p, events, risk, cold = evaluate_v1(x, SPECS, {}, simulate=True)
    assert scores.validation.eq("pending").all()
    assert set(risk.cohort) == set(cold.cohort) == {"strong+weak", "weak"}
    part = scores.loc[scores.fold.eq("pooled") & scores.path.eq("selected")].set_index(
        "cohort"
    )
    assert part.loc["strong+weak", "answers"] == 56
    assert part.loc["weak", "answers"] == 28
    weak = p.loc[p.path.eq("selected") & p.source_id.str.endswith(("-1", "-1-0"))]
    assert part.loc["weak", "brier"] == pytest.approx(
        ((weak.p_neg - weak.sign.lt(0)) ** 2).mean()
    )
    assert "confidence" not in p
    scores2, p2, events2, _, _ = evaluate_v1(
        x.assign(confidence="strong"), SPECS, {}, simulate=True, sign_agreement=0.90
    )
    pd.testing.assert_frame_equal(p, p2)
    assert events == events2
    assert scores2.validation.eq("passed").all()
    assert scores2.loc[scores2.cohort.eq("weak"), "log_loss"].isna().all()


def test_vote_and_agreement_guards():
    x = fixture().assign(confidence="strong")
    for bad in [0.8999, np.nan, 1.1]:
        with pytest.raises(ValueError, match="agreement"):
            evaluate_v1(x, SPECS, {}, simulate=True, sign_agreement=bad)
    with pytest.raises(ValueError, match="accepted"):
        evaluate_v1(x.assign(confidence="rejected"), SPECS, {}, simulate=True)
    with pytest.raises(ValueError, match="on-target"):
        evaluate_v1(x.assign(off_target=True), SPECS, {}, simulate=True)
