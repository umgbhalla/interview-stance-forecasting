import itertools
from collections import defaultdict
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..schema import T1, T2, T3, T4


def summary(records):
    histories = defaultdict(list)
    for r in records:
        day = date.fromisoformat(r["date"]).toordinal()
        histories[r["topic"]].append((day, r["stance"], r["hedge"]))
    for topic, values in histories.items():
        days, y, h = np.asarray(values).T
        x = days - days.mean()
        slope = float((x @ y) / (x @ x)) if x @ x else 0.0
        yield dict(
            zip(
                T2,
                (
                    topic,
                    int(y[-1]),
                    float(y.mean()),
                    slope,
                    len(y),
                    int(day - days[-1]),
                    float(h.mean()),
                ),
                strict=True,
            )
        )


def embed(questions):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def asset(path):
        return hf_hub_download(
            "BAAI/bge-small-en-v1.5",
            path,
            revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            token=False,
        )

    tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=512)
    session = ort.InferenceSession(
        asset("onnx/model.onnx"), providers=["CPUExecutionProvider"]
    )
    tokens = tokenizer.encode_batch(questions)
    inputs = {
        "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
        "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
    }
    inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"])
    vectors = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[
        0
    ][:, 0]
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def links(records, vectors):
    for i, r in enumerate(records):
        prior = [j for j, t in enumerate(records[:i]) if t["date"] < r["date"]]
        nearest = score = None
        if prior:
            sims = vectors[prior] @ vectors[i]
            nearest = records[prior[int(sims.argmax())]]["source_id"]
            score = float(sims.max())
        yield dict(
            zip(
                T4,
                (
                    r["source_id"],
                    r["episode_id"],
                    r["date"],
                    r["question"],
                    nearest,
                    score,
                    r.get("attribution_method"),
                ),
                strict=True,
            )
        )


def placements(records):
    for r in records:
        for a in (1, 2):
            p = {
                **r,
                "axis": a,
                "position": float(r[f"axis{a}"]),
                "reason": r[f"reason{a}"],
            }
            yield {k: p[k] for k in T3}


def write_tables(out, records, vectors):
    if (
        not records
        or any(r.get("split", "train") != "train" for r in records)
        or any(a["date"] > b["date"] for a, b in itertools.pairwise(records))
    ):
        raise ValueError("Expected chronological training records only")
    out.mkdir(exist_ok=True, parents=True)
    columns = (*T1, "target") if "target" in records[0] else T1
    tables = {
        "t1": [{k: r[k] for k in columns} for r in records],
        "t2": list(summary(records)),
        "t3": list(placements(records)),
        "t4": list(links(records, vectors)),
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), out / (name + ".parquet"))
    axes = []
    for t in tables["t2"]:
        weights = [
            sum(abs(r[f"axis{a}"]) for r in records if r["topic"] == t["topic"])
            for a in (1, 2)
        ]
        if weights[0] != weights[1]:
            axes.append({"topic": t["topic"], "axis": int(np.argmax(weights)) + 1})
    pq.write_table(
        pa.Table.from_pylist(
            axes, schema=pa.schema([("topic", pa.string()), ("axis", pa.int64())])
        ),
        out / "topic_axes.parquet",
    )


def write_tracks(out, records, vectors, sources):
    """Keep the full train series at the legacy path and rebuild primary links."""
    tagged = []
    for r in records:
        method = sources[r["episode_id"]]
        if method not in {"publisher_label", "caption_excerpt"}:
            raise ValueError("Unknown attribution method")
        tagged.append({**r, "attribution_method": method})
    publisher = [
        i for i, r in enumerate(tagged) if r["attribution_method"] == "publisher_label"
    ]
    if publisher:
        write_tables(
            out / "publisher", [tagged[i] for i in publisher], vectors[publisher]
        )
    write_tables(out, tagged, vectors)
