import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from decode_predict.train_calibration import (
    FOLD_SHA,
    FOLDS,
    ROOT,
    calibrate,
    fit_platt,
    sha,
)


def test_fold_counts_and_pin():
    assert sha(FOLDS) == FOLD_SHA
    x = pd.read_csv(FOLDS)
    assert x.question_id.is_unique
    assert x.fold.value_counts().to_dict() == {
        -1: 11,
        0: 187,
        1: 39,
        2: 60,
        3: 31,
        4: 19,
    }
    frozen = json.loads((ROOT / "prereg/W_C-platt.json").read_text())
    assert frozen["folds_sha256"] == FOLD_SHA
    assert calibrate(0.5, frozen) == pytest.approx(expit(frozen["intercept"]))


def test_weight_and_scope():
    p = np.repeat([0.2, 0.5, 0.8], 2)
    truth = expit(-0.2 + 0.6 * logit(p))
    x = pd.DataFrame(
        {
            "p_neg": p,
            "weight": np.where(np.arange(6) % 2, 1 - truth, truth),
            "sign": [-1, 1] * 3,
            "fold": 1,
            "split": "train",
        }
    )
    assert fit_platt(x) == pytest.approx({"intercept": -0.2, "slope": 0.6})
    for bad in [x.assign(split="sealed"), x.assign(fold=0)]:
        with pytest.raises(ValueError):
            fit_platt(bad)
