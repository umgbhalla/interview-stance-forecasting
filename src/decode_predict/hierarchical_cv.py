"""C8/B6 train-only host forecasts for host_eval.evaluate_predictions."""

import numpy as np
import pandas as pd

from .cv import folds
from .host_features import KNN_COLUMNS, knn_negativity
from .negativity import HierarchicalNegativity

TAGS = ["q_length", "q_controversy", "q_target_type", "q_framing", "q_relationship"]


def hierarchical_cv(rows, *, tags=TAGS):
    """Supply one screened track from load_train joined to masked host tags."""
    if "split" in rows and not rows.split.isin(["train"]).all():
        raise ValueError("host CV requires training rows only")
    if (
        not rows.source_id.is_unique
        or rows.question_id.isna().any()
        or (
            rows.groupby("question_id")[["episode_id", "date", *tags, "q_format"]]
            .nunique(dropna=False)
            .gt(1)
            .any()
            .any()
        )
    ):
        raise ValueError("expected unique sources and consistent question metadata")
    parts = []
    for fold, (fit, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        # Score each question once. Attach its labels only after forecasting.
        inputs = (
            valid[[*KNN_COLUMNS, *tags, "q_format"]]
            .drop_duplicates("question_id")
            .copy()
        )
        if set(inputs.question_id).intersection(fit.question_id):
            raise ValueError("question crosses the fit boundary")
        history = fit[[*KNN_COLUMNS, "sign"]]
        for frame in (fit, inputs):
            rates = knn_negativity(history, frame[KNN_COLUMNS])
            frame["q_cold"] = np.isnan(rates)
            frame["q_knn"] = np.where(np.isnan(rates), 1 / 3, rates)
        model = HierarchicalNegativity([*tags, "q_knn", "q_cold"])
        model.fit(fit)
        baseline = model.drift.predict_stance_proba(inputs)
        p = model.predict_neg(inputs)
        # The binary challenger only changes the mass assigned to negative
        # outcomes. Preserve drift's conditional proportions inside each side.
        challenger = baseline.copy()
        challenger[:, :2] *= p[:, None] / baseline[:, :2].sum(axis=1, keepdims=True)
        challenger[:, 2:] *= (1 - p[:, None]) / baseline[:, 2:].sum(
            axis=1, keepdims=True
        )
        for name, five in (("drift", baseline), ("hierarchical", challenger)):
            sign = np.column_stack(
                (five[:, :2].sum(axis=1), five[:, 2], five[:, 3:].sum(axis=1))
            )
            pred = inputs[["question_id"]].assign(
                p_neg=sign[:, 0],
                p_zero=sign[:, 1],
                p_pos=sign[:, 2],
                pred_sign=sign.argmax(axis=1) - 1,
                pred_stance=five.argmax(axis=1) - 2,
                model=name,
                fold=fold,
                tau=0.0,
                threshold=np.nan,
                annual_sd=model.annual_sd if name == "hierarchical" else np.nan,
            )
            labels = valid[
                [
                    "source_id",
                    "episode_id",
                    "question_id",
                    "date",
                    "sign",
                    "stance",
                    "weight",
                ]
            ]
            parts.append(labels.merge(pred, on="question_id", validate="many_to_one"))
    return pd.concat(parts, ignore_index=True)
