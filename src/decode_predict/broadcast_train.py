"""Replay reviewed publisher turns for the pre-2025 broadcast batch, locally."""

import json
import re
from datetime import date
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from selectolax.lexbor import LexborHTMLParser

from .broadcast import (
    FRESH,
    OUT,
    RAW,
    labelled_turns,
    mediasum_first_batch,
    pair,
    read_sources,
    verified_inventory,
    write_csv,
)

REGISTRY = "105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03"
KING = "broadcast-lkl-20071102"
FABER = "broadcast-cnbc-20241113"
DAMON = "broadcast-ampr-20240213"
# Reviewed source indices only. Exclude dialogue, promos, unsourced archive
# montages, acceptance speeches and co-guests. Preserve the full provenance.
INTERVIEWS = {
    "CNN-26624": ({"SYLVESTER"}, [15, 16]),
    "CNN-30839": ({"PAUL VERCAMMEN", "VERCAMMEN"}, [4, 7, 10, 12, 16, 18]),
    "CNN-134214": ({"LEMON"}, [8, 11]),
    "CNN-149279": (
        {"AMANPOUR", "CHRISTIANE AMANPOUR"},
        [1, 3, 5, 7, 9, 11, 13, 22, 30, 46, 48],
    ),
    "CNN-158908": ({"ELLEN DEGENERES"}, [91, 93]),
    "CNN-214766": ({"JIMMY FALLON", "FALLON"}, [1, 3, 5]),
    "CNN-240884": ({"MAHER"}, [3, 6, 8, 11, 13, 15]),
    "CNN-245981": ({"MAHER"}, [36, 38, 39, 41]),
    "CNN-287345": ({"BILL SIMMONS", "SIMMONS"}, [11, 13, 15]),
    "CNN-121090": ({"KING"}, [8, 13, 16, 24, 26, 30]),
}
# Freeze-01 same-show or same-host 5-gram matches >= .30, including
# transitive matches. Only non-interview sources matched this threshold.
ALIASES = {
    "broadcast-CNN-30905": "broadcast-CNN-30878",
    "broadcast-CNN-30917": "broadcast-CNN-30878",
    "broadcast-CNN-37032": "broadcast-CNN-37018",
    "broadcast-CNN-198036": "broadcast-CNN-198034",
    "broadcast-CNN-199334": "broadcast-CNN-199317",
    "broadcast-CNN-201690": "p17",
    "broadcast-CNN-201943": "broadcast-CNN-201908",
    "broadcast-CNN-201947": "broadcast-CNN-201908",
    "broadcast-CNN-201967": "broadcast-CNN-201908",
    "broadcast-CNN-220546": "broadcast-CNN-220518",
    "broadcast-CNN-220562": "broadcast-CNN-220518",
    "broadcast-CNN-225883": "broadcast-CNN-225808",
    # Same URL, or reviewed rebroadcasts of the same appearance.
    "broadcast-CNN-121090": KING,
    "broadcast-CNN-245981": "broadcast-CNN-240884",
    "broadcast-CNN-240381": "broadcast-CNN-240884",
    "broadcast-CNN-241369": "broadcast-CNN-240884",
    "broadcast-CNN-130003": "broadcast-CNN-122131",
}
HOSTS = {
    KING: {"KING", "LARRY KING"},
    FABER: {"DAVID FABER"},
    FRESH: {"GROSS", "TERRY GROSS"},
}
FOLLOWUPS = {
    KING: {57, 59, 192, 205, 211, 213, 219, 281},
    FRESH: {46, 48, 89, 153, 155, 186, 188, 193, 215},
    FABER: {38, 40, 82},
    "broadcast-CNN-149279": {4, 8},
}


def html_turns(key, data):
    """Offsets refer to decoded paragraphs or CNN nonempty br-delimited lines."""
    page = LexborHTMLParser(data)
    selector = {
        FRESH: ".type-segment__transcript__inner p",
        FABER: ".entry-content p",
    }.get(key, ".cnnBodyText")
    lines = []
    for node in page.css(selector):
        if key in {KING, DAMON}:
            for br in node.css("br"):
                br.replace_with("\n")
            lines.extend(
                line.strip() for line in node.text().splitlines() if line.strip()
            )
        else:
            lines.append(node.text())
    if not lines:
        raise ValueError("Empty publisher page")
    previous = ""
    for i, line in enumerate(lines):
        # Three CNN lines contain more than one speaker.
        for part in re.finditer(
            r"(?:^| {3,})(.+?)(?= {3,}(?:B\. AFFLECK|KING):|$)", line, re.DOTALL
        ):
            body = part[1]
            label = re.match(
                r"([A-Z][A-Z .,\-']*(?:,\"[^\"]+\")?|BEN AFFLECK, DIRECTOR, \"GONE BABY GONE\"):\s*",
                body,
            )
            speaker = label[1] if label else ""
            if label:
                body = body[label.end() :]
            start = part.end(1) - len(body.lstrip())
            if not speaker and not body.startswith("(") and key in {KING, FRESH}:
                speaker = previous
            if body.startswith("(") and not label:
                previous = ""
            else:
                previous = speaker
            yield {
                "source": key,
                "unit": i,
                "speaker": speaker,
                "start": start,
                "end": start + len(body.strip()),
                "text": body.strip(),
                "continued": not label and bool(speaker),
            }


def coalesce(turns):
    """Keep each component span so a merged paragraph is exactly replayable."""
    merged = []
    for i, t in enumerate(turns):
        if t["text"] in {"(LAUGHTER)", "(CROSSTALK)"}:
            continue
        if t.get("continued") and merged and t["speaker"] == merged[-1]["speaker"]:
            merged[-1]["text"] += " " + t["text"]
            merged[-1]["parts"].append(i)
        else:
            merged.append({**t, "parts": [i]})
    return merged


def reviewed(row, turns):
    key = row["id"]
    if key in HOSTS:
        hosts = HOSTS[key]
        blocked = {
            i
            for i, t in enumerate(turns)
            if (key == FRESH and (not 33 <= t["unit"] < 244 or 78 <= t["unit"] <= 83))
            or (
                key == KING
                and (70 <= t["unit"] <= 76 or t["unit"] >= 294 or t["unit"] in {48, 50})
            )
        }
    else:
        hosts, keep = INTERVIEWS.get(key.removeprefix("broadcast-"), (set(), []))
        blocked = {
            i
            for i, t in enumerate(turns)
            if "AFFLECK" in t["speaker"] and i not in keep
        }
    follow = {i for i, t in enumerate(turns) if t["unit"] in FOLLOWUPS.get(key, set())}
    # Reviewed question units: retain the full preceding turn in provenance,
    # end the question at its final interrogative before a trailing fragment.
    trimmed = {
        KING: {17, 51, 79, 119, 127, 161},
        FRESH: {118, 145, 151, 161, 193, 196, 222, 227},
        FABER: {29, 61},
    }
    units = []
    for t in turns:
        if t["unit"] in trimmed.get(key, set()) and t["speaker"] in hosts:
            t = {**t, "text": t["text"][: t["text"].rindex("?") + 1]}
        units.append(t)
    for r in pair(row, units, hosts, excluded=blocked, followups=follow):
        yield {**r, "appearance_id": ALIASES.get(key, key)}


def build(registry=Path("data/raw/broadcast/registry.json"), raw=RAW, out=OUT):
    blob = registry.read_bytes()
    if sha256(blob).hexdigest() != REGISTRY:
        raise ValueError("Registry changed")
    reg = json.loads(blob)
    allowed = {
        r["id"]: r
        for r in reg["candidates"]
        if r["lane"] == "broadcast" and not r["sealed"] and r["id"] in reg["train"]
    }
    inv = verified_inventory(out)
    first = mediasum_first_batch(inv)
    rows = first + [
        r
        for r in inv["manifest.csv"] + inv["supplement.csv"]
        if r["id"] in allowed and r not in first
    ]
    if len(rows) != 94 or set(allowed) != {r["id"] for r in rows}:
        raise ValueError("Unexpected TRAIN membership")
    pairs, provenance, audit = [], [], []
    for r in rows:
        key = r["id"]
        if (
            any(r[k] != allowed[key][k] for k in ("date", "sha256"))
            or r["date"] >= "2025-01-01"
        ):
            raise ValueError(key)
        if key in {KING, FABER, DAMON}:
            data = (raw / f"{key}.html").read_bytes()
            if sha256(data).hexdigest() != r["sha256"]:
                raise ValueError(key)
            spans = list(html_turns(key, data))
        else:
            blobs = read_sources(r, raw, approved=allowed, cutoff=date(2025, 1, 1))
            spans = list(
                html_turns(key, blobs[0][1]) if key == FRESH else labelled_turns(blobs)
            )
        turns = coalesce(spans)
        provenance.append({"episode_id": key, "spans": spans, "turns": turns})
        matches = list(reviewed(r, turns))
        alias = ALIASES.get(key, key)
        status = "interview" if matches else "no_verified_interview"
        if key == "broadcast-CNN-121090":
            status = "publisher_supersedes"
            matches = []
        pairs.extend(matches)
        audit.append(
            {
                "episode_id": key,
                "appearance_id": alias,
                "status": status,
                "turns": len(matches),
                "linked": sum(bool(m["question_id"]) for m in matches),
                "questions": len(
                    {m["question_id"] for m in matches if m["question_id"]}
                ),
            }
        )
    (raw / "provenance.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in provenance)
    )
    pq.write_table(pa.Table.from_pylist(pairs), raw / "turns.parquet")
    write_csv(out / "pairing.csv", audit)
    return pairs


if __name__ == "__main__":
    build()
