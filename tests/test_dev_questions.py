import numpy as np
import pandas as pd
import pytest

from decode_predict import dev_questions as dev


def test_dev_host_only_screen_before_embedding(monkeypatch):
    hosts = pd.DataFrame(
        {
            "question_id": ["a", "b", "c"],
            "source_id": ["1", "2", "3"],
            "episode_id": "ep",
            "date": "2020-02-02",
            "attribution_method": "publisher_label",
            "host_question": ["What about education?", "excluded", "unresolved"],
        }
    )
    review = pd.DataFrame(
        {
            "question_id": ["a", "b", "c"],
            "ref_topic_leaf": ["P06", "X02", "N02"],
            "ref_target_type": ["policy_or_issue", "unresolved", "unresolved"],
            "basis": "review",
        }
    )
    metadata = pd.DataFrame(
        {"date": ["2020-02-02"], "title": ["Fresh Air"]}, index=["ep"]
    )
    calls = []

    def encode(texts):
        calls.append(texts)
        return np.eye(1, 384)

    monkeypatch.setattr(dev, "embed", encode)

    def project(q):
        return dev.project(q, review, {"1", "2", "3"}, {"ep"}, metadata)

    result = project(hosts)
    assert result.question_id.tolist() == ["a"] and result.ref_is_policy.all()
    assert result.q_length.tolist() == [3] and "host_question" not in result
    for bad in (
        hosts.assign(sign=0),
        hosts.assign(answer="leak"),
        hosts.assign(source_id="test"),
        hosts.assign(episode_id="future"),
        hosts.assign(date="2021-02-02"),
    ):
        with pytest.raises(ValueError):
            project(bad)
    assert calls == [["What about education?"]]
