"""Stage MediaSum source bytes and metadata without opening any sealed transcript."""

import csv
import json
import re
from collections import defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path

import yaml
from selectolax.lexbor import LexborHTMLParser

RAW = Path("data/raw/ben-affleck/ingest-v2/broadcast")
OUT = Path("data/derived/ben-affleck/ingest-v2/broadcast")
FRESH = "broadcast-fresh-20130115"
FALLON = "broadcast-yt-tRYTPeIHrA4"
# Dates of syndicated excerpts refer to the original show.
ORIGINAL = {
    "CNN-214766": ("2013-09-16", "Late Night with Jimmy Fallon", "Jimmy Fallon"),
    "CNN-287345": ("2016-06-22", "Any Given Wednesday", "Bill Simmons"),
    **{
        f"CNN-{n}": ("2014-10-03", "Real Time with Bill Maher", "Bill Maher")
        for n in (240381, 240383, 240884, 241369, 245981)
    },
}


def source_url(row):
    if row["mediasum_id"].startswith("NPR-"):
        return row["url"]
    match = re.fullmatch(
        r"https?://transcripts.cnn.com/TRANSCRIPTS/(\d{4})/(\d\d)/(\w+)\.(\d+)\.html",
        row["url"],
    )
    if not match:
        raise ValueError(row["url"])
    yymm, day, show, segment = match.groups()
    return f"https://transcripts.cnn.com/show/{show}/date/20{yymm[:2]}-{yymm[2:]}-{day}/segment/{segment}"


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def stage(primary, raw=RAW, out=OUT):
    """Use the supplied local JSONL files. Preserve each source's turn indices."""
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path("configs/ben-affleck.yaml").read_text())
    known = {s["url"]: s["id"] for s in config["sources"] if "url" in s}
    groups = defaultdict(list)
    seen = {}
    audit = []
    with (primary / "research/mediasum_affleck.csv").open() as file:
        for row in csv.DictReader(file):
            if row["kind"] != "affleck_speaker":
                continue
            key = row["mediasum_id"]
            if (
                not re.fullmatch(r"(CNN|NPR)-\d+", key)
                or date.fromisoformat(row["date"]).year > 2020
            ):
                raise ValueError(key)
            url = source_url(row)
            result = {"id": key, "have": row["have"], "status": "", "owner": ""}
            audit.append(result)
            if not int(row["n_affleck_turns"]):
                result["status"] = "clip_only"
                continue
            if url in known:
                result.update(status="v1_url", owner=known[url])
                continue
            data = (primary / f"data/raw/ben-affleck/mediasum/{key}.jsonl").read_bytes()
            digest = sha256(data).hexdigest()
            if digest in seen:
                result.update(status="same_bytes", owner=seen[digest])
                continue
            seen[digest] = key
            (raw / f"{key}.jsonl").write_bytes(data)
            result.update(
                status="segment" if groups[url] else "candidate",
                owner=groups[url][0][0]["mediasum_id"] if groups[url] else key,
            )
            groups[url].append((row, data))
    manifests = []
    for url, parts in groups.items():
        row = parts[0][0]
        key = row["mediasum_id"]
        episode = "broadcast-" + key
        dt, show, host = ORIGINAL.get(key, (row["date"], row["program"], row["hosts"]))
        ids = [r["mediasum_id"] for r, _ in parts]
        data = b"".join(blob for _, blob in parts)
        manifests.append(
            {
                "id": episode,
                "date": dt,
                "show": show,
                "host": host,
                "title": row["title"] or f"{show} ({row['date']})",
                "url": url,
                "attribution_method": "publisher_label",
                "sha256": sha256(data).hexdigest(),
                "access": "MediaSum nbroad/mediasum, research only, rights retained by broadcaster",
                "date_basis": "MediaSum air date"
                if dt == row["date"]
                else f"Original show air date, CNN excerpt {row['date']}",
                "outlet": key.split("-")[0],
                "format": "broadcast",
                "caption_type": "transcript",
                "source_ids": " ".join(ids),
            }
        )
    manifests.append(
        {
            "id": FRESH,
            "date": "2013-01-15",
            "show": "Fresh Air",
            "host": "Terry Gross",
            "title": "Affleck On 'Argo' And The 1979 Hostage Crisis.",
            "url": "https://freshairarchive.org/segments/affleck-argo-and-1979-hostage-crisis-0",
            "attribution_method": "publisher_label",
            "sha256": sha256((raw / f"{FRESH}.html").read_bytes()).hexdigest(),
            "access": "Public WHYY archive, copyright retained, local research only",
            "date_basis": "WHYY episode date",
            "outlet": "NPR",
            "format": "broadcast",
            "caption_type": "transcript",
            "source_ids": FRESH,
        }
    )
    manifests.append(
        {
            "id": FALLON,
            "date": "2026-01-13",
            "show": "The Tonight Show Starring Jimmy Fallon",
            "host": "Jimmy Fallon",
            "title": "Ben Affleck Was Psyched to Visit Matt Damon on the Set of The Odyssey (Extended) | The Tonight Show",
            "url": "https://youtu.be/tRYTPeIHrA4",
            "attribution_method": "caption_excerpt",
            "sha256": "",
            "access": "Official channel metadata only, en-US manual track listed, rights retained",
            "date_basis": "TV Guide S13E52 air date, upload 2026-01-14",
            "outlet": "NBC",
            "format": "late_night",
            "caption_type": "manual",
            "source_ids": "tRYTPeIHrA4",
        }
    )
    write_csv(
        out / "manifest.csv", sorted(manifests, key=lambda x: (x["date"], x["id"]))
    )
    write_csv(out / "screen.csv", audit)


def read_sources(row, raw, *, approved, cutoff):
    """Validate the registry decision and byte pin before decoding TRAIN data."""
    key = row["id"]
    if (
        key not in approved
        or date.fromisoformat(row["date"]) >= cutoff
        or row["attribution_method"] != "publisher_label"
    ):
        raise ValueError("Not an authorized publisher TRAIN source")
    ids = row["source_ids"].split()
    if key == FRESH and ids == [FRESH]:
        blobs = [(FRESH, (raw / f"{FRESH}.html").read_bytes())]
    elif (
        ids
        and key == "broadcast-" + ids[0]
        and all(re.fullmatch(r"(CNN|NPR)-\d+", i) for i in ids)
    ):
        blobs = [(i, (raw / f"{i}.jsonl").read_bytes()) for i in ids]
    else:
        raise ValueError("Invalid source IDs")
    if sha256(b"".join(data for _, data in blobs)).hexdigest() != row["sha256"]:
        raise ValueError("Source bytes changed")
    return blobs


def labelled_turns(blobs):
    """Index the decoded JSONL text field or the decoded WHYY paragraph.

    start/end are zero-based Unicode offsets, end exclusive. Keep segment
    boundaries even when multiple records belong to the same broadcast.
    """
    for source, data in blobs:
        if source == FRESH:
            page = LexborHTMLParser(data)
            paragraphs = page.css(".type-segment__transcript__inner p")
            if not paragraphs:
                raise ValueError("Transcript missing")
            for i, p in enumerate(paragraphs):
                line = p.text()
                label, sep, body = line.partition(":")
                if not sep or len(label) > 55:
                    label, body = "", line
                yield {
                    "source": source,
                    "unit": i,
                    "speaker": label.strip(),
                    "text": body.strip(),
                    "start": len(line) - len(body.lstrip()),
                    "end": len(line.rstrip()),
                }
        else:
            for line in data.splitlines():
                r = json.loads(line)
                yield {
                    "source": source,
                    "unit": r["turn_index"],
                    "speaker": r["speaker"],
                    "text": r["text"],
                    "start": 0,
                    "end": len(r["text"]),
                }


def pair(row, turns, hosts, *, excluded=(), followups=()):
    """Pair only explicit host prompts. Never jump a clip or a co-guest.

    Exclusions and reviewed follow-up question indices refer to the local
    provenance table, which contains all original speaker turns.
    """
    key = row["id"]
    active = chain = None
    number = 0
    for i, t in enumerate(turns):
        if i == 0 or t["source"] != turns[i - 1]["source"]:
            active = chain = None
        label = t["speaker"].strip().upper()
        name = label.split(",")[0]
        if i in excluded or not t["text"].strip():
            active = chain = None
            continue
        if name in hosts:
            if t["text"].strip().endswith("?"):
                active = i
                if chain is None or i not in followups:
                    chain = i
            elif not re.fullmatch(
                r"(?:mm[- ]?hmm|right|yeah|uh-huh)[.!]?",
                t["text"].strip(),
                re.IGNORECASE,
            ):
                active = None
            continue
        if name not in {"BEN AFFLECK", "AFFLECK", "MR. AFFLECK", "B. AFFLECK"}:
            active = chain = None
            continue
        yield {
            "episode_id": key,
            "date": row["date"],
            "turn_id": number,
            "question_id": f"{key}:q:{active}" if active is not None else None,
            "chain_id": f"{key}:q:{chain}" if active is not None else None,
            "question": turns[active]["text"] if active is not None else None,
            "text": t["text"],
            "host_index": active,
            "answer_index": i,
            "status": "direct" if active is not None else "no adjacent host",
            "attribution_method": row["attribution_method"],
        }
        number += 1


# Candidate inventory only. The cross-lane split and appearance registry
# are independent inputs from the data owner, required before pairing.
INVENTORY_SHA256 = {
    "manifest.csv": "8dbf13f04824e678a8ba8b6d8200100e5bc016ebf8bf5ac3151146c3cf7f3309",
    "screen.csv": "1b226dbbb52868388f959323bf77e4e49e9206d85cd7b7a92bccb071e07a1852",
    "supplement.csv": "b830eab8e93dc207933359b612bdf2221e7a88817cff0acb85c928004dd14b3f",
}


def verified_inventory(out=OUT):
    """Read the three pinned metadata files from private revision 3a0d2595."""
    result = {}
    for name, digest in INVENTORY_SHA256.items():
        blob = (out / name).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError(f"Changed broadcast inventory: {name}")
        result[name] = list(csv.DictReader(blob.decode().splitlines(keepends=True)))
    return result


def mediasum_first_batch(inventory):
    """Resolve have=no records to their staged episodes, including reruns.

    The census 'have' flag used show and date, so a byte-identical earlier
    broadcast marked 'yes' can still be the primary for a 'no' rerun.
    """
    screen = {r["id"]: r for r in inventory["screen.csv"]}
    owners = set()
    for entry in screen.values():
        if entry["have"] != "no" or entry["status"] in {"clip_only", "v1_url"}:
            continue
        owner = screen[entry["owner"]]
        if owner["status"] == "segment":
            owner = screen[owner["owner"]]
        if owner["status"] != "candidate":
            raise ValueError("Unresolved MediaSum appearance")
        owners.add("broadcast-" + owner["id"])
    batch = [r for r in inventory["manifest.csv"] if r["id"] in owners]
    if len(batch) != len(owners) or {r["id"] for r in batch} != owners:
        raise ValueError("Missing or duplicated MediaSum manifest row")
    return batch
