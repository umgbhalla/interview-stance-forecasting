import pytest

from decode_predict.host_topic_batches import packet


def host(episode, i):
    return {
        "episode_id": episode,
        "question_id": f"{episode}:q:{i}",
        "host_index": i,
        "question": f"host {episode} {i}",
        "answer_turn": "never copy this",
        "topic_code": "hidden",
        "sign": 1,
    }


def test_only_earlier_host_turns_in_episode():
    hosts = [host("A", i) for i in [11, 10, 2, 2, 1]] + [host("B", 11)]
    rows = packet({("A", "A:q:11"), ("B", "B:q:11")}, hosts)
    assert rows == [
        {
            "question_id": "A:q:11",
            "host_question": "host A 11",
            "preceding_host_turns": ["host A 2", "host A 10"],
        },
        {
            "question_id": "B:q:11",
            "host_question": "host B 11",
            "preceding_host_turns": [],
        },
    ]


def test_bad_links_fail():
    targets = {("A", "A:q:1")}
    for inputs in (
        [],
        [host("B", 1)],
        [host("A", 1), {**host("A", 1), "question": "conflict"}],
        [{**host("A", 1), "host_index": 5}],
    ):
        with pytest.raises(ValueError):
            packet(targets, inputs)
