import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .schema import QUESTIONS
from .transform.tables import write_tables


def fixtures(seed: int = 0):
    rng = random.Random(seed)
    records = []
    for i in range(12):
        topic = ["books", "music", "games"][i % 3]
        stance = rng.randint(-2, 2)
        quote = f"I rate {topic} {stance}."
        records.append(
            {
                "episode_id": f"e{i}",
                "date": f"2020-{i + 1:02d}-01",
                "topic": topic,
                "stance": stance,
                "hedge": i % 2 == 0,
                "quote": quote,
                "attribution_method": "synthetic",
                "span_start": 0,
                "span_end": len(quote),
                "source_id": f"e{i}:0:0",
                "axis1": stance if i % 3 == 0 else 0,
                "axis2": stance if i % 3 else 0,
                "reason1": "fixture",
                "reason2": "fixture",
                "question": f"What about {topic}?",
            }
        )
    out = Path("data/fixtures")
    write_tables(out, records, np.eye(3)[np.arange(12) % 3])
    questions = [
        dict(
            zip(
                QUESTIONS,
                (f"q{i}", t, "2021-01-01", i < 3, rng.randint(-2, 2)),
                strict=True,
            )
        )
        for i, t in enumerate(["books", "music", "games", "gardening"])
    ]
    pq.write_table(pa.Table.from_pylist(questions), out / "questions.parquet")
