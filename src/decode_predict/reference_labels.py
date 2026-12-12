"""C4 reference topic overlay on frozen R6. Preserve original signs and offsets."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from .transform.topic_review import bank
from .typed_train import load_questions

EXCLUDE = {
    "p2:50:0": "film dialogue",
    "p2:69:0": "film dialogue",
    "rose5394:24:472": "imitating complacent directors",
    "-gCdhW0_5SM:0:0": "voicing a hypothetical fan",
}
REFERENCE = "9bea8ee15ff646db71e6e3dcc57f07e4610b2a49bf288ca22f7d9fdddfe04cae"


def overlay(r6, reference, turns, questions, train, parents):
    if set(r6.source_id) != set(reference.source_id) or not EXCLUDE.keys() <= set(
        r6.source_id
    ):
        raise ValueError("Reference and frozen R6 IDs differ")
    if (
        not r6.episode_id.isin(train).all()
        or not r6.stance.isin([-2, -1, 0, 1, 2]).all()
    ):
        raise ValueError("Outside TRAIN or invalid stance")
    if not reference.ref_topic_leaf.map(parents).eq(reference.ref_topic_parent).all():
        raise ValueError("Invalid topic hierarchy")
    data = r6.merge(reference, on="source_id", validate="one_to_one")
    links = turns.set_index(["episode_id", "turn_id"], verify_integrity=True)
    result = []
    for row in data.itertuples():
        episode, turn, _ = row.source_id.split(":")
        src = links.loc[(episode, int(turn))]
        if (
            episode != row.episode_id
            or row.date != src.date
            or row.attribution_method != src.source
            or src.text[row.span_start : row.span_end] != row.quote
        ):
            raise ValueError("Invalid source alignment")
        if row.source_id in EXCLUDE:
            continue
        eligible = src.question_id in questions and not row.ref_topic_parent.startswith(
            ("N", "X", "S06")
        )
        result.append(
            {
                "source_id": row.source_id,
                "episode_id": episode,
                "date": row.date,
                "question_id": src.question_id,
                "attribution_method": row.attribution_method,
                "stance": row.stance,
                "sign": int(row.stance > 0) - int(row.stance < 0),
                "answer_topic_parent": row.ref_topic_parent,
                "answer_topic_leaf": row.ref_topic_leaf,
                "answer_target_changed": row.target_changed == "yes",
                "eligible_r6": eligible,
            }
        )
    return pd.DataFrame(result)


def main():
    raw = Path("data/raw/ben-affleck")
    out = Path("data/derived/ben-affleck")
    questions = load_questions(raw, out)
    ref = (
        Path.home()
        / "projects/decode-predict/decode-predict"
        / out
        / "r6_topic_v3_reference.csv"
    )
    if sha256(ref.read_bytes()).hexdigest() != REFERENCE:
        raise ValueError("Changed reference")
    original = pd.read_parquet(out / "pilot-gold-r6/t1.parquet")
    labels = overlay(
        original,
        pd.read_csv(ref),
        pd.read_parquet(raw / "host_turns.parquet"),
        set(questions.question_id),
        json.loads((out / "splits.json").read_text())["train"],
        bank()[0],
    )
    path = out / "labels-r6-topicv3.parquet"
    if path.exists():
        pd.testing.assert_frame_equal(labels, pd.read_parquet(path))
    else:
        labels.to_parquet(path, index=False)
    eligible = labels[labels.eligible_r6]
    joined = eligible.merge(
        questions,
        on=["question_id", "episode_id", "date", "attribution_method"],
        validate="many_to_one",
    )
    assert len(joined) == len(eligible)
    print(path.resolve(), sha256(path.read_bytes()).hexdigest(), len(labels))
    print(
        eligible.groupby("attribution_method").agg(
            {"source_id": "size", "question_id": "nunique"}
        )
    )
    print(
        "excluded",
        labels.answer_topic_parent.value_counts().filter(
            items=["S06", "N01", "N02", "X01", "X02", "X03"]
        ),
    )


if __name__ == "__main__":
    main()
