"""Run the two registered synthetic controls. No real outcome inputs."""

import pandas as pd

from decode_predict.situation import scores, signature_cv


def fixture(interaction):
    rows = []
    contexts = []
    for i, day in enumerate(pd.date_range("2000-01-01", periods=24)):
        promo = bool(i % 2)
        contexts.append(
            {
                "appearance_id": str(i),
                "medium": "talk",
                "occasion": "press_tour" if promo else "retrospective",
                "initiated_by": "own_promotion" if promo else "outlet_initiated",
                "host_stance_prior": "neutral",
                "promotional": promo,
            }
        )
        for topic in range(2):
            sign = -1 if bool(topic) ^ (interaction and promo) else 1
            rows.append(
                {
                    "episode_id": str(i),
                    "date": day.date().isoformat(),
                    "source_id": f"s{i}-{topic}",
                    "question_id": f"q{i}-{topic}",
                    "split": "train",
                    "topic": f"E0{topic + 1}",
                    "q_embedding": [topic, 1 - topic],
                    "attribution_method": "publisher_label",
                    "ref_is_policy": False,
                    "q_length": 5,
                    "weight": 1.0,
                    "sign": sign,
                    "stance": sign,
                }
            )
    mapping = pd.DataFrame({"episode_id": list(map(str, range(24)))})
    return (
        pd.DataFrame(rows),
        pd.DataFrame(contexts),
        mapping.assign(tour_id=mapping.episode_id),
    )


if __name__ == "__main__":
    for control in (True, False):
        predictions = signature_cv(*fixture(control))
        print("Synthetic", "XOR" if control else "topic only")
        print(predictions.groupby(["model", "fold"]).choice.first().unstack())
        print(scores(predictions).round(4).to_string(index=False))
