"""Pair reviewed, labelled turns in official ECI panel and hearing records."""

import re
from dataclasses import dataclass

# Offsets are Unicode code points in the original .htm or the local pdftotext
# output, before whitespace folding. Keep source line numbers for review.
GPO_LABEL = re.compile(
    r"^    (?P<label>The Chairman|The Chair|Chairman [A-Za-z'-]+|"
    r"(?:Mr\.|Mrs\.|Ms\.|Dr\.|Senator|Ambassador) [A-Za-z'-]+"
    r"(?: of [A-Za-z ]+)?)[.](?=\s|--)",
    re.MULTILINE,
)
PANEL_LABEL = re.compile(
    r"^[ \t\f]*(?P<label>(?:MR|MS|DR|SEN|AMB)\. [A-Z'-]+|[A-Z][A-Z. ()-]+|Q):(?=[ \t])",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Turn:
    line: int
    label: str
    start: int
    end: int
    text: str


def parse(source, pattern):
    labels = list(pattern.finditer(source))
    for i, match in enumerate(labels):
        end = labels[i + 1].start() if i + 1 < len(labels) else len(source)
        body = source[match.end() : end]
        start = end - len(body.lstrip())
        end = match.end() + len(body.rstrip())
        if start >= end:
            continue
        yield Turn(
            source.count("\n", 0, match.start()) + 1,
            match["label"],
            start,
            end,
            " ".join(source[start:end].split()),
        )


def pairs(episode, date, turns, hosts, links):
    """Use explicit links by source line so other witnesses never supply a prompt."""
    by_line = {turn.line: turn for turn in turns}
    answers = [
        turn
        for turn in turns
        if turn.label.casefold() in {"mr. affleck", "ben affleck"}
    ]
    if not answers or {a.line for a in answers} != links.keys():
        raise ValueError("Review all and only labelled Affleck turns")
    for index, answer in enumerate(answers):
        host_line = links[answer.line]
        host = by_line.get(host_line)
        if host_line is not None and (
            not host
            or host.line >= answer.line
            or host.label not in hosts
            or host.label.casefold() in {"mr. affleck", "ben affleck"}
        ):
            raise ValueError(f"Invalid host for line {answer.line}")
        yield {
            "episode_id": episode,
            "date": date,
            "turn_id": index,
            "question_id": f"{episode}:q:{host_line}" if host else None,
            "question": host.text if host else None,
            "text": answer.text,
            "host_index": host_line,
            "answer_index": answer.line,
            "status": "reviewed" if host else "no question",
            "attribution_method": "publisher_label",
        }
