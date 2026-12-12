"""Replay the cleared ECI batch with python -m decode_predict.gov_batch."""

import json
import subprocess
from dataclasses import asdict
from datetime import date
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq

from .gov_context import appearance_context
from .gov_qa import GPO_LABEL, PANEL_LABEL, Turn, pairs, parse
from .gov_sources import MANIFEST, RAW, inventory, read_train_source

FREEZE = "105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03"
PDF_TEXT = "22f10de04c41d124f773113ec0de1ec024e37c8d11754590ef3dc3914258ca9d"

# One-based publisher label lines. Each answer maps to its reviewed prompt.
# Continuations share a question ID. Openings, floor handoffs, banter and
# closing remarks remain available with a null question.
LINKS = {
    "gov-csis": {
        134: 82,
        468: 464,
        633: None,
        637: None,
        640: None,
        642: None,
        648: 643,
        728: 643,
        749: None,
        971: None,
    },
    "gov-112hhrg65058": {
        1730: None,
        1872: None,
        2355: 2347,
        2421: 2397,
        2470: 2397,
        2618: 2614,
        2683: None,
        2745: 2735,
        2763: 2735,
        2844: 2840,
        2951: 2901,
        3024: 2991,
        3156: 3113,
        3214: 3189,
    },
    "gov-112hhrg79557": {
        2185: None,
        2349: None,
        2477: 2441,
        2696: 2682,
        2779: 2762,
        2900: 2835,
        2945: 2934,
        2977: 2973,
        3071: 2986,
        3086: None,
        3140: 3094,
        3172: None,
        3201: 3162,
        3277: None,
        3328: None,
    },
    "gov-113shrg92601": {
        2562: None,
        2933: 2921,
        2959: 2921,
        2995: 2974,
        3160: 3044,
        3172: 3044,
        3221: None,
        3277: None,
        3292: 3281,
        3366: None,
        3525: 3501,
        3593: 3580,
        3621: None,
        3630: None,
        3639: 3631,
        3644: 3631,
        3672: 3669,
        3712: 3709,
    },
    "gov-114shrg59104631": {
        653: None,
        1823: 1810,
        1869: 1864,
        2014: 2007,
        2051: None,
        2055: 2052,
        2291: 2283,
        2334: 2325,
        2365: 2359,
        2428: 2397,
        2600: None,
        2603: None,
        2743: None,
        2749: 2718,
        2842: None,
        2900: 2823,
        2978: None,
        3012: 2956,
        3053: 2956,
    },
}
HOSTS = {
    "gov-csis": {"JENNIFER COOKE", "MS. COOKE"},
    "gov-112hhrg65058": {
        "Mr. Smith",
        "Mr. Payne",
        "Mr. Fortenberry",
        "Ms. Bass",
        "Mr. McDermott",
    },
    "gov-112hhrg79557": {
        "The Chairman",
        "Mr. Smith",
        "Mr. Coffman",
        "Mr. West",
        "Mr. McIntyre",
        "Ms. Sanchez",
        "Mr. Larsen",
    },
    "gov-113shrg92601": {
        "The Chairman",
        "Senator Boxer",
        "Senator McCain",
        "Senator Barrasso",
        "Senator Coons",
        "Senator Flake",
        "Senator Markey",
    },
    "gov-114shrg59104631": {
        "Senator Graham",
        "Senator Leahy",
        "Senator Merkley",
        "Senator Murphy",
        "Senator Coons",
    },
}
# Trim introductions, other addressees, headings and appended written material.
# Inclusive line bounds, with None retaining the speaker boundary.
BOUNDS = {
    "gov-csis": {82: (131, None), 637: (None, 638), 971: (None, 996)},
    "gov-112hhrg65058": {1872: (None, 1953), 2901: (None, 2907), 2991: (2992, 2996)},
    "gov-112hhrg79557": {
        2185: (None, 2346),
        2349: (None, 2438),
        2441: (2464, None),
        2682: (2684, None),
        3094: (None, 3116),
    },
    "gov-113shrg92601": {
        2562: (None, 2697),
        2974: (2979, None),
        3044: (3052, None),
        3501: (3505, None),
    },
    "gov-114shrg59104631": {
        653: (None, 808),
        1810: (1814, None),
        2283: (2287, None),
        2397: (2405, None),
        2718: (2728, 2738),
    },
}
# Standalone chair calls before headings and a written response after adjournment.
SKIP = {
    "gov-112hhrg79557": {2181, 3959},
    "gov-113shrg92601": {2557},
    "gov-114shrg59104631": {649},
}


def reviewed_turns(key, source):
    links = LINKS[key]
    starts = [0] + [i + 1 for i, c in enumerate(source) if c == "\n"]
    pattern = PANEL_LABEL if key == "gov-csis" else GPO_LABEL
    for t in parse(source, pattern):
        if t.line in SKIP.get(key, ()):
            continue
        if t.line not in links.values() and t.label.casefold() not in {
            "ben affleck",
            "mr. affleck",
        }:
            continue
        first, last = BOUNDS[key].get(t.line, (None, None))
        start = starts[first - 1] if first else t.start
        end = starts[last] if last else t.end
        end = start + len(source[start:end].rstrip())
        start = end - len(source[start:end].lstrip())
        if not t.start <= start < end <= t.end:
            raise ValueError((key, t.line))
        yield Turn(t.line, t.label, start, end, " ".join(source[start:end].split()))


def approved_ids(blob, rows):
    if sha256(blob).hexdigest() != FREEZE:
        raise ValueError("Changed freeze 01")
    registry = json.loads(blob)
    approved = set(registry["train"]) - set(registry["held_out_v2"])
    eligible = {
        (r["id"], r["date"], r["sha256"])
        for r in registry["candidates"]
        if r["lane"] == "gov"
        and not r["sealed"]
        and r["id"] in approved
        and r["date"] < "2025-01-01"
    }
    if eligible != {(r["id"], r["date"], r["sha256"]) for r in rows}:
        raise ValueError("Unapproved government candidate")
    return {r[0] for r in eligible}


def main():
    rows = inventory()["manifest.csv"]
    approved = approved_ids(
        (MANIFEST.parent.parent / "freeze-01/registry.json").read_bytes(), rows
    )
    answers = []
    provenance = []
    summary = []
    for row in rows:
        key = row["id"]
        data = read_train_source(key, approved=approved, cutoff=date(2025, 1, 1))
        if key == "gov-csis":
            data = subprocess.run(
                ["pdftotext", "-nopgbrk", "-", "-"],
                input=data,
                capture_output=True,
                check=True,
            ).stdout
            if sha256(data).hexdigest() != PDF_TEXT:
                raise ValueError("CSIS PDF rendering changed")
        (RAW / f"{key}.txt").write_bytes(data)
        turns = list(reviewed_turns(key, data.decode()))
        provenance.extend({"episode_id": key, **asdict(t)} for t in turns)
        batch = list(pairs(key, row["date"], turns, HOSTS[key], LINKS[key]))
        answers.extend(batch)
        prompts = [r["question_id"] for r in batch if r["question_id"]]
        summary.append(
            {
                "appearance_id": key,
                "date": row["date"],
                "attribution_method": "publisher_label",
                "turns": len(batch),
                "paired": len(prompts),
                "questions": len(set(prompts)),
                "legacy_clip": {
                    "gov-112hhrg79557": "Q4B8GZeW0uw",
                    "gov-114shrg59104631": "1AXidnUv7kU",
                }.get(key),
            }
        )
        print(key, len(batch), len(prompts), len(set(prompts)))
    for name, records in [("provenance", provenance), ("turns", answers)]:
        pq.write_table(pa.Table.from_pylist(records), RAW / f"{name}.parquet")

    pq.write_table(
        pa.Table.from_pylist(summary), MANIFEST.with_name("pair_counts.parquet")
    )
    pq.write_table(
        appearance_context(), MANIFEST.with_name("appearance_context.parquet")
    )


if __name__ == "__main__":
    main()
