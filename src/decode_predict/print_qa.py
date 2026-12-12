"""Parse an already cleared, speaker-labelled print interview or junket page."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Literal

from selectolax.lexbor import LexborHTMLParser


def read_print_source(
    root: Path,
    row: Mapping[str, str],
    *,
    approved: set[str],
    cutoff: date,
) -> bytes:
    """Open a verified manifest row only after the registry releases its TRAIN ID."""
    key = row["id"]
    if (
        key not in approved
        or not re.fullmatch(r"print-[a-z0-9-]+", key)
        or date.fromisoformat(row["date"]) >= cutoff
        or row["attribution_method"] != "publisher_label"
        or row["format"] not in {"print_qa", "junket_transcript"}
        or not row["sha256"]
    ):
        raise ValueError("Not an approved print TRAIN source")
    suffix = ".pdf" if row["url"].lower().endswith(".pdf") else ".html"
    data = (root / (key + suffix)).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Source bytes changed for {key}")
    return data


@dataclass(frozen=True)
class PrintTurn:
    index: int  # Zero-based nonempty paragraph or <br> line, including gaps.
    label: str
    role: Literal["host", "subject", "other"]
    text: str
    block: int
    line: int
    start: int
    end: int


def _lines(html: bytes | str, selector: str):
    page = LexborHTMLParser(html)
    for node in page.css("script, style, noscript, template, [hidden]"):
        node.decompose()
    for i, block in enumerate(page.css(selector)):
        lines = [[]]
        for node in block.traverse(include_text=True):
            if node.tag == "-text":
                lines[-1].append(node.text())
            elif node.tag == "br":
                lines.append([])
        for j, chunks in enumerate(lines):
            line = "".join(chunks)
            if line.strip():
                yield i, j, line


def _aliases(labels: Sequence[str]) -> set[str]:
    if isinstance(labels, str):
        raise TypeError("Expected a list of speaker aliases")
    aliases = {" ".join(label.split()).casefold() for label in labels}
    if not aliases or any(not label or ":" in label for label in aliases):
        raise ValueError("Invalid speaker aliases")
    return aliases


def parse_print_qa(
    html: bytes | str,
    *,
    selector: str,
    hosts: Sequence[str],
    subjects: Sequence[str] = ("Ben Affleck", "Affleck"),
) -> list[PrintTurn]:
    """Use exact episode-specific labels. Supply unambiguous aliases on panels.

    Select non-overlapping paragraph nodes in the interview body. Unlabelled
    lines leave gaps, so adjacent output rows need not be adjacent speakers.
    Each turn points to a zero-based block, br-separated line and half-open
    Unicode span in the decoded line, before whitespace normalization.
    Review mixed lines and bare labels before attempting to use those pages.
    """
    host_labels, subject_labels = _aliases(hosts), _aliases(subjects)
    if host_labels & subject_labels:
        raise ValueError("Host and subject aliases overlap")
    aliases = "|".join(map(re.escape, sorted(host_labels | subject_labels)))
    embedded = re.compile(rf"(?<!\w)(?i:{aliases})\s*:|(?<!\w)[A-Z][\w.’'-]*\s*:")
    turns = []
    for index, (block, line, raw) in enumerate(_lines(html, selector)):
        label, colon, body = raw.partition(":")
        label, text = " ".join(label.split()), " ".join(body.split())
        if not colon or not label:
            continue
        key = label.casefold()
        if key in host_labels:
            role = "host"
        elif key in subject_labels:
            role = "subject"
        else:
            role = "other"
        if not text or embedded.search(text):
            raise ValueError(f"Review speaker boundary at line {index}")
        start = len(raw) - len(body.lstrip())
        end = len(raw.rstrip())
        turns.append(PrintTurn(index, label, role, text, block, line, start, end))
    for role in ("host", "subject"):
        if not any(turn.role == role for turn in turns):
            raise ValueError(f"No labelled {role} turns")
    return turns


def print_pairs(
    turns: Sequence[PrintTurn],
    *,
    episode_id: str,
    date: str,
    reviewed: Mapping[int, int] | None = None,
) -> list[dict]:
    """Build local TRAIN rows for a cleared episode, using source line indices.

    Only explicit reviewed answer-to-host indices may bridge gaps or co-guests.
    Keep the full PrintTurn records as local provenance alongside these rows.
    """
    reviewed = reviewed or {}
    hosts = {t.index: t for t in turns if t.role == "host"}
    answers = [t for t in turns if t.role == "subject"]
    if reviewed.keys() - {a.index for a in answers}:
        raise ValueError("Unknown reviewed answer")
    rows = []
    for turn_id, answer in enumerate(answers):
        host = hosts.get(reviewed.get(answer.index, answer.index - 1))
        if answer.index in reviewed:
            if host is None or host.index >= answer.index:
                raise ValueError("Reviewed host must precede answer")
            status = "reviewed"
        elif host is None:
            status = "no adjacent host"
        else:
            status = "direct" if "?" in host.text else "statement"
        rows.append(
            {
                "episode_id": episode_id,
                "date": date,
                "turn_id": turn_id,
                "question_id": f"{episode_id}:q:{host.index}" if host else None,
                "question": host.text if host else None,
                "text": answer.text,
                "host_index": host.index if host else None,
                "answer_index": answer.index,
                "status": status,
                "attribution_method": "publisher_label",
            }
        )
    return rows
