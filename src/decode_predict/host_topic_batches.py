"""Export blind TRAIN host wording and preceding host context only."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

from .v1_manifest import ROOT, pinned, save

DEST = Path("runs/host-topic")
LABEL_HASH = "399643bda8762812919a34250b2760d2646a0fc8a0dbe71921e9b2797e8a3147"
HOST_COLUMNS = ["episode_id", "question_id", "host_index", "question"]


def packet(targets, hosts):
    unique = {}
    for row in hosts:
        episode = row["episode_id"]
        q = row["question_id"]
        if not q:
            continue
        i = row["host_index"]
        text = row["question"]
        if i is None or not text or not text.strip() or q != f"{episode}:q:{i}":
            raise ValueError(f"invalid host record {q}")
        if unique.setdefault((episode, i), (q, text)) != (q, text):
            raise ValueError(f"conflicting host text {q}")
    history = defaultdict(lambda: deque(maxlen=2))
    result = []
    for (episode, _), (q, text) in sorted(unique.items()):
        if (episode, q) in targets:
            result.append(
                {
                    "question_id": q,
                    "host_question": text,
                    "preceding_host_turns": list(history[episode]),
                }
            )
        history[episode].append(text)
    if len(result) != len(targets) or len({r["question_id"] for r in result}) != len(
        targets
    ):
        raise ValueError("missing or duplicate questions")
    return result


def inputs():
    path = ROOT / "labels-v1.parquet"
    if sha256(path.read_bytes()).hexdigest() != LABEL_HASH:
        raise ValueError("labels changed")
    labels = pq.read_table(
        path,
        columns=["episode_id", "question_id"],
        filters=[("model_eligible", "=", True), ("split", "=", "train")],
    ).to_pylist()
    targets = {(r["episode_id"], r["question_id"]) for r in labels}
    episodes = sorted({e for e, _ in targets})
    if (len(labels), len(targets), len(episodes)) != (670, 347, 44):
        raise ValueError("changed TRAIN scope")
    hosts = []
    for lane in ["legacy", "broadcast", "gov", "print"]:
        path = pinned(lane, ROOT / "inputs" / f"{lane}.parquet")
        hosts.extend(
            pq.read_table(
                path, columns=HOST_COLUMNS, filters=[("episode_id", "in", episodes)]
            ).to_pylist()
        )
    return packet(targets, hosts)


def main():
    rows = inputs()
    batches = []
    for i in range(0, len(rows), 50):
        chunk = rows[i : i + 50]
        name = f"batch-{i // 50 + 1:03d}/questions.json"
        batches.append(
            {"path": name, "questions": len(chunk), "sha256": save(DEST / name, chunk)}
        )
    manifest = {
        "labels_sha256": LABEL_HASH,
        "questions": len(rows),
        "context_counts": Counter(len(r["preceding_host_turns"]) for r in rows),
        "batches": batches,
    }
    print(save(DEST / "manifest.json", manifest), manifest)


if __name__ == "__main__":
    main()
