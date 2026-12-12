"""Reproduce the training examples used to name the v2 vocabulary locally."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from .tables import embed


def exemplars(texts):
    vectors = np.concatenate(
        [embed(texts[i : i + 64]) for i in range(0, len(texts), 64)]
    )
    vectors -= vectors.mean(0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    centers = vectors[np.random.default_rng(0).choice(len(vectors), 30, replace=False)]
    for _ in range(20):
        labels = (vectors @ centers.T).argmax(1)
        centers = np.array([vectors[labels == j].mean(0) for j in range(len(centers))])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    for i, center in enumerate(centers):
        yield (
            int((labels == i).sum()),
            [texts[j] for j in np.argsort(-vectors @ center)[:3]],
        )


def training_texts(old, current, records, turns):
    original = set(old["train"])
    train = set(current["train"])
    if (
        old["held_out"] != current["held_out"]
        or not original <= train
        or train.intersection(current["held_out"])
        or not old["sha256"].items() <= current["sha256"].items()
    ):
        raise ValueError("Expected a train-only extension")
    if any(r["episode_id"] not in original for r in records):
        raise ValueError("Expected prior training quotes only")
    texts = [r["quote"] for r in records]
    texts.extend(
        r["text"][:350]
        for r in turns
        if r["episode_id"] in train - original and len(r["text"]) > 80
    )
    return texts


if __name__ == "__main__":
    import sys

    previous = Path(sys.argv[1])
    cfg = yaml.safe_load(Path("configs/ben-affleck.yaml").read_text())

    def load_split(folder, digest):
        raw = (folder / "splits.json").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected split")
        return json.loads(raw)

    texts = training_texts(
        load_split(previous, cfg["previous_split_sha256"]),
        load_split(Path("data/derived/ben-affleck"), cfg["split_sha256"]),
        pq.read_table(previous / "t1.parquet").to_pylist(),
        pq.read_table("data/raw/ben-affleck/episodes.parquet").to_pylist(),
    )
    for size, examples in exemplars(texts):
        print(size, *examples, sep=" | ")
