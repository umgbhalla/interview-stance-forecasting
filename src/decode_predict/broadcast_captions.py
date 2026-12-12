"""Parse local VTT cues with conservative, explicit speaker attribution.

Offsets index the original VTT string (Unicode code points, end exclusive).
Text is kept verbatim so every turn can be recovered by slicing that string.
"""

import re

_CUE = re.compile(
    r"^(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}\s+-->\s+"
    r"(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}(?:\s+.*)?$"
)
_MARKER = re.compile(r">>|&gt;&gt;")
_LABEL = re.compile(r"\s*([^:\n<>]{1,55}):\s*")


def parse_vtt(vtt, source, host):
    """Yield cue turns; attribute only exact, explicit host or Ben Affleck labels.

    Unlabelled turns remain unattributed. If a cue contains another explicit
    label, all turns in that cue remain unattributed: it may have multiple
    guests. No speaker is carried across markers or cue boundaries.
    """
    host = host.strip()
    if not host or host.casefold() == "ben affleck":
        raise ValueError("A distinct host name is required")
    names = {host.casefold(): host, "ben affleck": "Ben Affleck"}
    unit = 0
    # A VTT cue is a blank-line-delimited block with a timing line first,
    # or second after an optional cue identifier. Ignore metadata blocks.
    for block in re.finditer(r"[^\r\n]+(?:\r?\n[^\r\n]+)*", vtt):
        lines = list(re.finditer(r"[^\r\n]+", block.group()))
        if not lines or lines[0].group().startswith(
            ("WEBVTT", "NOTE", "STYLE", "REGION")
        ):
            continue
        timing = 0 if _CUE.fullmatch(lines[0].group()) else 1
        if timing >= len(lines) or not _CUE.fullmatch(lines[timing].group()):
            continue
        if timing + 1 >= len(lines):
            unit += 1
            continue
        start = block.start() + lines[timing + 1].start()
        end = block.end()
        cue = vtt[start:end]
        markers = list(_MARKER.finditer(cue))
        spans = []
        if not markers:
            spans.append((0, len(cue), None))
        else:
            if cue[: markers[0].start()].strip():
                spans.append((0, markers[0].start(), None))
            for j, marker in enumerate(markers):
                a = marker.end()
                b = markers[j + 1].start() if j + 1 < len(markers) else len(cue)
                label = _LABEL.match(cue, a, b)
                spans.append(
                    (
                        label.end() if label else a,
                        b,
                        label.group(1).strip() if label else None,
                    )
                )
        ambiguous = any(
            label and label.casefold() not in names for _, _, label in spans
        )
        for a, b, label in spans:
            while a < b and cue[a].isspace():
                a += 1
            while b > a and cue[b - 1].isspace():
                b -= 1
            if a < b:
                yield {
                    "source": source,
                    "unit": unit,
                    "speaker": names.get(label.casefold(), "")
                    if label and not ambiguous
                    else "",
                    "text": cue[a:b],
                    "start": start + a,
                    "end": start + b,
                }
        unit += 1


def feed_coverage(payload):
    """Count separated feed segments and possible direct-address transitions.

    A speaker number only identifies a cluster. Only propose a transition
    when the respondent differs from the interviewer. The caller must verify
    the host and exclude multi-guest stretches before accepting any link.
    """
    segments = payload["segments"]
    speakers = payload["speakers"]
    candidates = []
    for i, segment in enumerate(segments):
        speaker = segment["speaker"]
        if not isinstance(speaker, int) or not 0 <= speaker < len(speakers):
            raise ValueError("Invalid feed speaker index")
        text = " ".join(w["text"] for w in segment["words"])
        if (
            i + 1 < len(segments)
            and segments[i + 1]["speaker"] != speaker
            and re.search(r"(?:^|[,!?]\s*)ben(?: affleck)?[,?]", text, re.IGNORECASE)
            and text.rstrip().endswith("?")
        ):
            candidates.append((i, i + 1))
    return len(segments), candidates
