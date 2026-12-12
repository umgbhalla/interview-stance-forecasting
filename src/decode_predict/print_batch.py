"""Replay the manually reviewed freeze-01 print boundaries on Hyperion.

HTML indices refer to nonempty p lines (plus h5 for the Gonzo questions).
PDF indices are zero-based lines from pdftotext -layout. Each provenance
span refers to decoded text before whitespace normalization. A blank host
label denotes an explicitly reviewed question printed in bold.
"""

import csv
import re
import subprocess
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .print_context import contexts, date_sources
from .print_qa import PrintTurn, _lines, print_pairs, read_print_source

OUT = Path("data/derived/ben-affleck/ingest-v2/print")
RAW = Path("data/raw/ben-affleck/ingest-v2/print")

# Answer index -> host index. Never use editorial section headings as questions.
LINKS = {
    "c061": {i: i - 1 for i in (4, 6, 11, 14, 16, 18, 20, 22, 24, 39, 41, 43)},
    "c081": {9: 8, 14: 13, 19: 18, 24: None, 26: None},
    "c116": {i: i - 1 for i in (5, 7, 9, 12, 14, 16)},
    "c121": {i: i - 1 for i in range(3, 40, 2)},
    "c129": dict.fromkeys((4, 9, 17, 20, 32)),
    "c132": {
        14: 12,
        16: 15,
        21: None,
        37: 36,
        39: 38,
        61: None,
        64: None,
        71: 69,
        73: 72,
        77: 75,
        83: 82,
        85: 84,
    },
    "c147": {8: 6, 10: 9, 13: 12, 18: 16, 20: 19},
    "c151": {3: 2, 14: 13},
    "c128": {3: 2, 7: 5, 13: 10, 18: 17, 22: 20, 25: 24},
    "bafta-2013": {
        6: None,
        11: None,
        19: 13,
        44: 39,
        73: 66,
        80: 66,
        90: 86,
        119: None,
        139: 135,
        143: 135,
        147: 135,
    },
}
# Verified continuations include paragraph boundaries, never another speaker.
CONTINUE = {
    "c081": {9, 14},
    "c116": {9},
    "c129": {4, 17},
    "c132": {39, 85},
    "c147": {10},
    "c151": {3, 14},
}
PDF = {
    "c128": [2, 3, 5, 7, 10, 13, 17, 18, 20, 22, 24, 25, 26],
    "bafta-2013": [
        4,
        6,
        8,
        11,
        13,
        17,
        19,
        27,
        34,
        37,
        39,
        44,
        66,
        71,
        73,
        78,
        80,
        86,
        90,
        98,
        101,
        105,
        108,
        114,
        116,
        118,
        119,
        121,
        123,
        126,
        135,
        137,
        139,
        141,
        143,
        145,
        147,
        149,
    ],
}
EXCLUDE = {
    "c134": "explicit satire",
    **dict.fromkeys(("c070", "c100", "c136", "c138"), "no explicit answer labels"),
    **dict.fromkeys(
        ("slashfilm-2007", "c122", "c125", "c126", "c140", "c146", "c149"),
        "no labelled exchange",
    ),
}


def units(key, data):
    if key not in PDF:
        return dict(
            enumerate(_lines(data.decode("utf-8"), "p,h5" if key == "c147" else "p"))
        )
    text = subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=data, capture_output=True, check=True
    ).stdout.decode()
    lines = text.split("\n")
    starts = PDF[key]
    return {
        a: (0, a, "\n".join(lines[a:b]))
        for a, b in zip(starts, starts[1:] + [len(lines)], strict=True)
    }


def reviewed_turns(key, source):
    links = LINKS[key]
    hosts = set(links.values()) - {None}
    turns = []
    for i in sorted(set(links) | hosts):
        block, line, raw = source[i]
        subject = i in links
        if subject:
            pattern = r"(?:Ben Affleck:|Ben:|Affleck:|BA:|A[.:])"
        elif key in {"c132", "c151"}:
            pattern = ""
        else:
            pattern = r"(?:Q[.:]|MM:|ESQ:|DERMOT O'LEARY:|UNKNOWN SPEAKER:)"
        match = re.match(pattern, raw.lstrip(), re.IGNORECASE)
        if not match:
            raise ValueError(f"Review {key} label at {i}")
        label = match[0]
        start = len(raw) - len(raw.lstrip()[len(label) :].lstrip())
        end = len(raw.rstrip())
        if start >= end:
            raise ValueError("Empty reviewed turn")
        role = "subject" if subject else "host"
        turns.append(
            PrintTurn(
                i,
                label,
                role,
                " ".join(raw[start:end].split()),
                block,
                line,
                start,
                end,
            )
        )
    return turns


def episode(row, data):
    key = row["id"].removeprefix("print-")
    source = units(key, data)
    turns = reviewed_turns(key, source)
    links = LINKS[key]
    reviewed = {
        i: j
        for i, j in links.items()
        if j is not None and (i != j + 1 or key in {"c132", "c151"})
    }
    pairs = print_pairs(
        turns, episode_id=row["id"], date=row["date"], reviewed=reviewed
    )
    provenance = []
    for t in turns:
        provenance.append(dict(episode_id=row["id"], **vars(t), parent_index=t.index))
        if t.index in CONTINUE.get(key, ()):
            block, line, raw = source[t.index + 1]
            continuation = PrintTurn(
                t.index + 1,
                "",
                "subject",
                " ".join(raw.split()),
                block,
                line,
                len(raw) - len(raw.lstrip()),
                len(raw.rstrip()),
            )
            provenance.append(
                dict(episode_id=row["id"], **vars(continuation), parent_index=t.index)
            )
    for pair in pairs:
        index = pair["answer_index"]
        if pair["host_index"] != links[index]:
            raise ValueError("Host alignment changed")
        pair["text"] = " ".join(
            p["text"] for p in provenance if p["parent_index"] == index
        )
    return pairs, provenance


def build(registry, raw=RAW, out=OUT):
    from .ingest_registry import approved_ids

    manifest = out / "manifest.csv"
    allowed = approved_ids(registry, "print", manifest)
    if allowed != {"print-" + k for k in LINKS.keys() | EXCLUDE.keys()}:
        raise ValueError("Review changed candidate membership")
    pairs, spans, summary, accepted = [], [], [], []
    with manifest.open() as f:
        for row in csv.DictReader(f):
            key = row["id"].removeprefix("print-")
            results = []
            if key in LINKS:
                data = read_print_source(
                    raw, row, approved=allowed, cutoff=date(2025, 1, 1)
                )
                results, parts = episode(row, data)
                accepted.append(row)
                pairs.extend(results)
                spans.extend(parts)
            summary.append(
                {
                    "episode_id": row["id"],
                    "reason": EXCLUDE.get(key),
                    "answers": len(results),
                    "paired": sum(r["question_id"] is not None for r in results),
                }
            )
    for table, name in ((pairs, "turns"), (spans, "provenance")):
        pq.write_table(pa.Table.from_pylist(table), raw / (name + ".parquet"))
    pq.write_table(pa.Table.from_pylist(summary), out / "pair_counts.parquet")
    context = contexts(accepted)
    pq.write_table(context, out / "appearance_context.parquet")
    pq.write_table(date_sources(accepted, context), out / "appearance_dates.parquet")
    return summary


if __name__ == "__main__":
    build(OUT.parent / "freeze-01" / "registry.json")
