"""C7/C9 TRAIN ladder on #4938 outcomes and #4916 question inputs."""

from pathlib import Path

import pandas as pd

from .floor import floor_cv
from .hierarchical_cv import hierarchical_cv
from .host_eval import sha
from .host_ladder import ladder_cv
from .ladder import RUNGS
from .next_stage import comparisons, next_cv
from .primary import _check_rows
from .typed_train import META, load_questions

LABEL_SHA = "b7b6f3a08391ea1210e0aba3c46cbb7d3c41cf30e2e57eecf1b6409497714014"
TOUR_SHA = "49df5b674af06f139b9dcfc1ffc39bbe2153cc41ad8f5871e251643726505e39"
OUTCOMES = ["source_id", *META, "eligible_r6", "sign", "stance"]


def join_labels(questions, labels, membership):
    if (
        not pd.api.types.is_bool_dtype(labels.eligible_r6)
        or labels.eligible_r6.isna().any()
    ):
        raise ValueError("Invalid R6 inclusion flag")
    selected = labels.loc[labels.eligible_r6, OUTCOMES]
    keys = ["source_id", "question_id", "episode_id", "attribution_method"]
    if (
        selected.empty
        or not membership.source_id.is_unique
        or len(selected.merge(membership[keys], on=keys)) != len(selected)
    ):
        raise ValueError("Outside eligible membership")
    rows = selected.merge(
        questions, on=META, how="left", validate="many_to_one", indicator=True
    )
    if not rows._merge.eq("both").all():
        raise ValueError("R6 question metadata mismatch")
    rows = (
        rows.drop(columns=["_merge", "eligible_r6"])
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
    )
    rows["weight"] = 1 / rows.groupby("question_id").source_id.transform("size")
    _check_rows(rows)
    return rows


def load_r6(raw, tables):
    q = load_questions(raw, tables)
    path = tables / "labels-r6-topicv3.parquet"
    tours = Path("configs/tours/ben-affleck.csv")
    if sha(path) != LABEL_SHA or sha(tours) != TOUR_SHA:
        raise ValueError("Unregistered R6 labels or tours")
    membership = pd.read_csv(tables / "audit-eligible-train-host-v1.csv")
    labels = pd.read_parquet(path, columns=OUTCOMES)
    return join_labels(q, labels, membership), pd.read_csv(tours)


def evaluate_track(rows, tours, checkpoint):
    primary, _ = next_cv(rows, tours)
    floor = floor_cv(rows.assign(ref_topic_leaf=rows.topic))
    external = floor[floor.model == "camp-line"].copy()
    base = floor[floor.model != "camp-line"].copy()
    base["pred_stance"] = base.pred_stance.astype(int)
    hierarchy = hierarchical_cv(
        rows.assign(
            q_policy=rows.ref_is_policy,
            q_parent=rows.ref_topic_parent,
            q_leaf=rows.topic,
        ),
        tags=["q_length", "q_policy", "q_target_type", "q_parent", "q_leaf"],
    )

    def baseline(frame):
        return (
            frame[frame.model == "drift"]
            .set_index("source_id")
            .sort_index()[["fold", "p_neg", "p_zero", "p_pos"]]
        )

    pd.testing.assert_frame_equal(
        baseline(primary), baseline(hierarchy), atol=1e-10, rtol=1e-10
    )
    predictions = pd.concat(
        [
            primary,
            base,
            ladder_cv(rows, checkpoint),
            hierarchy[hierarchy.model == "hierarchical"],
        ],
        ignore_index=True,
    )
    predictions["rung"] = predictions.rung.fillna(predictions.model.map(RUNGS))
    predictions["abstention_reason"] = predictions.abstention_reason.fillna("")
    if not predictions.pred_sign.eq(3).equals(predictions.abstention_reason.ne("")):
        raise ValueError("Missing abstention reason")
    predictions["tour_id"] = predictions.episode_id.map(
        tours.set_index("episode_id").tour_id
    )
    cutoffs = primary.groupby("fold").fit_end.first()
    predictions["fit_end"] = predictions.fit_end.fillna(predictions.fold.map(cutoffs))
    if (
        not predictions.fit_end.eq(predictions.fold.map(cutoffs)).all()
        or not predictions.date.gt(predictions.fit_end).all()
        or predictions.groupby("source_id").fold.nunique().gt(1).any()
        or predictions.tour_id.isna().any()
    ):
        raise ValueError("Inconsistent outer folds")
    scores = comparisons(predictions)
    scores["rung"] = scores.model.map(RUNGS)
    return predictions, scores, external.assign(rung="B2")
