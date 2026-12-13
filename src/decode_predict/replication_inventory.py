"""R3 availability screen. Stream existing public sources, emit only yearly counts."""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from .peer_scope import _name

GUESTS = {
    name.upper(): name
    for name in (
        "Angelina Jolie",
        "Arnold Schwarzenegger",
        "Bill Maher",
        "Brad Pitt",
        "Christine Lagarde",
        "George Clooney",
        "Jon Stewart",
        "Matt Damon",
        "Michael Moore",
        "Oprah Winfrey",
        "Sean Penn",
        "Spike Lee",
        "Tom Hanks",
        "Mario Draghi",
        "Jerome Powell",
        "Janet Yellen",
        "Ben Bernanke",
    )
}
HOSTS = {
    name.split()[-1]: name
    for name in (
        "LARRY KING",
        "PIERS MORGAN",
        "CHRISTIANE AMANPOUR",
        "WOLF BLITZER",
        "ANDERSON COOPER",
        "JAKE TAPPER",
        "DON LEMON",
        "A.J. HAMMER",
        "RICHARD QUEST",
        "TERRY GROSS",
        "SCOTT SIMON",
        "STEVE INSKEEP",
        "ROBERT SIEGEL",
        "MELISSA BLOCK",
        "MICHEL MARTIN",
        "AUDIE CORNISH",
        "NEAL CONAN",
        "DAVID GREENE",
        "MARY LOUISE KELLY",
    )
}
FOMC = "https://huggingface.co/datasets/fomcbench/fomcbench/resolve/6f4bdda2f92a56e7e1f435b0dd8d2c771a39ecd2/data/splits/"
MEDIA_HASHES = {
    "train": "cd713e926637b34930c1c5595c9e97cec6d514f4d95921a73e3da766b5ba75af",
    "validation": "313dfd682b25a6151a760632c06ba2bbb6fbb585a7df5301b524bdb07cb499a0",
    "test": "136c241cdb4fba03395df259d1153d60a61fe274215e78ee1fc96211feff6cde",
}
FED_HASHES = {
    "train": "dd9a2ea2c854936ab1d883b2239d9fc4fec8cef155987b966e713c9cf3554e69",
    "dev": "39194f78891614a45bfd52fd2757c419d6133aa909aa5ad1c53a839dcc99ef96",
    "test": "fc24f25e1fb6f2a7a10f05e84ed8e620aa973445a4ba8a3bf35c811fd37ef68f",
}
CLIP = re.compile(
    r"\b(?:CLIP|VIDEOTAPE|VOICE[ -]?OVER|SOUNDBITE|CROSSTALK|INAUDIBLE|COMMERCIAL BREAK)\b",
    re.IGNORECASE,
)


def media_pairs(doc):
    names = [_name(s) for s in doc["speaker"]]
    if len(names) != len(doc["utt"]):
        raise ValueError("Unaligned speaker list")
    present = set(names)
    guests = present.intersection(GUESTS)
    if not guests:
        return
    aliases = defaultdict(set)
    for name in present:
        if " " in name:
            aliases[name.split()[-1]].add(name)
    hosts = {h for h in HOSTS.values() if h in present or h in doc["program"].upper()}
    in_clip = False
    for i, guest in enumerate(names[1:]):
        for marker in re.finditer(
            r"\b(BEGIN|END) (?:VIDEO |AUDIO )?(?:CLIP|VIDEOTAPE)\b",
            doc["speaker"][i] + " " + doc["utt"][i],
            re.IGNORECASE,
        ):
            in_clip = marker[1].upper() == "BEGIN"
        if in_clip:
            continue
        host = names[i]
        if host in aliases and aliases[host] != {HOSTS.get(host)}:
            continue
        if HOSTS.get(host, host) not in hosts:
            continue
        if len(aliases[guest]) == 1:
            guest = next(iter(aliases[guest]))
        if guest not in guests:
            continue
        q, a = doc["utt"][i : i + 2]
        if any(CLIP.search(t) for t in (q, a, *doc["speaker"][i : i + 2])):
            continue
        yield GUESTS[guest], q, a


def media(root):
    for split, expected in MEDIA_HASHES.items():
        path = root / f"{split}.json"
        digest = sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                doc = json.loads(line)
                if not doc["url"]:
                    continue
                for person, q, a in media_pairs(doc):
                    yield person, doc["date"], q, a
        if digest.hexdigest() != expected:
            raise ValueError(f"MediaSum checksum mismatch for {split}")


def fed():
    for split, expected in FED_HASHES.items():
        digest = sha256()
        with urlopen(FOMC + split + ".jsonl", timeout=60) as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                if row["reporter_name"] and row["reporter_org"]:
                    yield (
                        row["chair_name"],
                        row["meeting_date"],
                        row["question_text"],
                        row["answer_text"],
                    )
        if digest.hexdigest() != expected:
            raise ValueError(f"FOMCBench checksum mismatch for {split}")


def inventory(rows):
    earliest = {}
    for person, day, question, answer in rows:
        try:
            d = date(*map(int, str(day).split("-")))
        except (TypeError, ValueError):
            continue
        if not question.rstrip().endswith("?"):
            continue
        parts = [" ".join(re.findall(r"\w+", t.casefold())) for t in (question, answer)]
        if not all(parts):
            continue
        key = person, sha256("\0".join(parts).encode()).digest()
        earliest[key] = min(d, earliest.get(key, d))
    grouped = defaultdict(Counter)
    for (person, _), d in earliest.items():
        grouped[person, d.year][d] += 1
    for (person, year), days in sorted(grouped.items()):
        yield person, year, len(days), days.total(), max(days.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mediasum", type=Path)
    args = parser.parse_args()
    counts = {
        "MediaSum": list(inventory(media(args.mediasum))),
        "FOMCBench": list(inventory(fed())),
    }
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        ["source", "candidate", "year", "dates", "pairs", "max_pairs_on_one_date"]
    )
    for source, rows in counts.items():
        for row in rows:
            out.writerow([source, *row])


if __name__ == "__main__":
    main()
