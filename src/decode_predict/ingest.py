"""Read publisher labels or reviewed, zero-based caption excerpts."""

import html
import json
import re
import subprocess
from datetime import date
from hashlib import sha256

import httpx
from dateutil.parser import parse
from selectolax.lexbor import LexborHTMLParser


def caption_lines(vtt):
    lines = []
    for line in vtt.splitlines():
        t = html.unescape(re.sub("<[^>]+>", "", line)).strip()
        if (
            not t
            or "-->" in t
            or t.startswith(("WEBVTT", "Kind:", "Language:"))
            or (lines and lines[-1] == t)
        ):
            continue
        lines.append(t)
    return lines


def captions(root, s):
    key = s["id"]
    url = "https://youtu.be/" + key
    info = root / f"{key}.info.json"
    path = root / f"{key}.en.vtt"
    if not (info.exists() and path.exists()):
        subprocess.run(
            [
                "yt-dlp",
                "--ignore-config",
                "--skip-download",
                "--write-subs",
                "--write-auto-subs",
                "--sub-langs",
                "en",
                "--write-info-json",
                "--no-playlist",
                "-o",
                str(root / "%(id)s.%(ext)s"),
                url,
            ],
            check=True,
        )
    meta = json.loads(info.read_text())
    lines = caption_lines(path.read_text())
    a, b = s["lines"]
    if not 0 <= a < b <= len(lines) or meta["id"] != key:
        raise ValueError(key)
    return (
        url,
        meta["title"],
        date.fromisoformat(meta["upload_date"]),
        meta["duration"],
        "caption_excerpt",
        [" ".join(lines[a:b]).removeprefix(">> ")],
    )


def published(root, s, cfg):
    path = root / (s["id"] + ".html")
    if not path.exists():
        path.write_bytes(
            httpx.get(s["url"], follow_redirects=True, timeout=30)
            .raise_for_status()
            .content
        )
    page = LexborHTMLParser(path.read_bytes())
    aired = page.css_first(".cnnBodyText")
    if aired:
        when = parse(aired.text().split(" - ")[0].removeprefix("Aired ")).date()
        title = " — ".join(
            page.css_first(c).text() for c in [".cnnTransStoryHead", ".cnnTransSubHead"]
        )
    else:
        when = date.fromisoformat(
            page.css_first("time[datetime]").attributes["datetime"][:10]
        )
        title = page.css_first("title").text().strip()
    labels = "|".join(map(re.escape, [cfg["name"], *cfg["aliases"]]))
    turns = []
    for p in page.css(s["selector"]):
        for br in p.css("br"):
            br.replace_with("\n")
        for line in p.text().splitlines():
            match = re.match(
                rf"(?i)^({labels})(?:,[^:]{{1,90}})?:\s*(.*)", line.strip()
            )
            if match:
                t = re.split(r"\s+[A-Z][A-Z ]{2,}:", match[2])[0]
                t = re.sub(r"^\(\d\d:\d\d:\d\d.*?\)\s*", "", t).strip()
                if t and t not in turns:
                    turns.append(t)
    return s["url"], title, when, None, "publisher_label", turns


def ingest(root, cfg):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest = []
    seen = set()
    for s in cfg["sources"]:
        key = s["id"]
        url, title, when, duration, source, turns = (
            published(root, s, cfg) if "url" in s else captions(root, s)
        )
        digest = sha256(json.dumps(turns, ensure_ascii=False).encode()).hexdigest()
        if not turns or seen.intersection([key, (title, duration), digest, url]):
            raise ValueError(f"empty or duplicate {key}")
        seen.update([key, (title, duration), digest, url])
        manifest.append(
            {
                "id": key,
                "url": url,
                "title": title,
                "date": when.isoformat(),
                "duration": duration,
                "source": source,
                "sha256": digest,
            }
        )
        for i, t in enumerate(turns):
            rows.append(
                {
                    "episode_id": key,
                    "date": when.isoformat(),
                    "turn_id": i,
                    "text": t,
                    "source": source,
                    "attribution_score": 1.0 if source == "publisher_label" else None,
                }
            )
    return sorted(manifest, key=lambda m: (m["date"], m["id"])), rows


def frozen_ingest(root, out, cfg):
    """Use manifest metadata to reproduce the cut before opening any train text."""
    import csv
    from pathlib import Path

    from .split import freeze

    path = out / "manifest.csv"
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                cfg["dataset"], f"{cfg['subject']}/manifest.csv", repo_type="dataset"
            )
        )
    with path.open() as f:
        manifest = list(csv.DictReader(f))
    split, digest = freeze(manifest, out / "splits.json")
    if digest != cfg["split_sha256"]:
        raise ValueError("Split checksum mismatch")
    sources = [s for s in cfg["sources"] if s["id"] in split["train"]]
    observed, rows = ingest(root, {**cfg, "sources": sources})
    fields = ("id", "date", "source", "sha256")

    def key(r):
        return tuple(r[k] for k in fields)

    if list(map(key, observed)) != [
        key(r) for r in manifest if r["id"] in split["train"]
    ]:
        raise ValueError("Train manifest changed")
    return manifest, rows, split, digest
