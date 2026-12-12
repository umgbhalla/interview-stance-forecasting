"""Stage the five ECI appearances without reading any transcript text."""

import csv
from datetime import date
from hashlib import sha256
from io import StringIO
from pathlib import Path

LANE = Path("ben-affleck/ingest-v2/gov")
RAW = Path("data/raw") / LANE
MANIFEST = Path("data/derived") / LANE / "manifest.csv"
MANIFEST_SHA256 = (
    "5968ea2f0620e41377fc46af7311b349211ad3747454c4dbc5f61ef11e8d1722"  # #4965
)
# Private candidate metadata at ba57a2f5. The shared split is separate.
INVENTORY_SHA256 = {
    "manifest.csv": MANIFEST_SHA256,
    "sealed-podcast-leads.csv": "3946ffd6165f571cf0fe0b11a5055a108709d75cd8c03605d324ef0392321ef1",
    "hearing-alias-candidates.csv": "f15961243bf02807634c85efbc495a1246ebcd9d3747ee29375bdd81f9ef974d",
}
CSIS = "https://csis-website-prod.s3.amazonaws.com/s3fs-public/event/101201_csis-drc_policy.pdf"

# Dates from the hearing or panel cover, not the upload timestamp.
SOURCES = {
    "csis.pdf": (
        "2010-11-30",
        "CSIS Africa Program",
        "Jennifer Cooke",
        "U.S. Foreign Policy in the Democratic Republic of Congo",
    ),
    "112hhrg65058.htm": (
        "2011-03-08",
        "House Foreign Affairs",
        "Christopher Smith",
        "The Democratic Republic of the Congo: Securing Peace in the Midst of Tragedy",
    ),
    "112hhrg79557.htm": (
        "2012-12-19",
        "House Armed Services",
        "Howard McKeon",
        (
            "Update on the Evolving Security "
            "Situation in the Democratic "
            "Republic of the Congo and "
            "Implications for U.S. National Security"
        ),
    ),
    "113shrg92601.htm": (
        "2014-02-26",
        "Senate Foreign Relations",
        "Robert Menendez",
        "Prospects for Peace in the Democratic Republic of Congo and Great Lakes Region",
    ),
    "114shrg59104631.htm": (
        "2015-03-26",
        "Senate Appropriations",
        "Lindsey Graham",
        "Diplomacy, Development, and National Security",
    ),
}


def inventory(directory=MANIFEST.parent):
    """Verify the archived metadata independently of any source access."""
    result = {}
    for name, digest in INVENTORY_SHA256.items():
        data = (directory / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed government inventory: {name}")
        result[name] = list(csv.DictReader(StringIO(data.decode())))
    return result


def read_train_source(
    episode_id, *, approved: set[str], cutoff: date, root=RAW, directory=MANIFEST.parent
):
    """Require the registry's TRAIN release before reading pinned source bytes."""
    files = {"gov-" + Path(name).stem: name for name in SOURCES}
    if episode_id not in approved or episode_id not in files:
        raise ValueError("Not an approved government TRAIN source")
    rows = inventory(directory)["manifest.csv"]
    row = next(r for r in rows if r["id"] == episode_id)
    if date.fromisoformat(row["date"]) >= cutoff:
        raise ValueError("Outside TRAIN window")
    data = (root / files[episode_id]).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed source bytes: {episode_id}")
    return data


def records(root):
    for filename, (day, show, host, title) in SOURCES.items():
        panel = filename == "csis.pdf"
        package = "CHRG-" + Path(filename).stem
        yield {
            "id": "gov-" + Path(filename).stem,
            "date": day,
            "show": show,
            "host": host,
            "title": title,
            "url": CSIS
            if panel
            else f"https://www.govinfo.gov/content/pkg/{package}/html/{package}.htm",
            "attribution_method": "publisher_label",
            "sha256": sha256((root / filename).read_bytes()).hexdigest(),
            "access": "Public CSIS PDF, Federal News Service transcript, rights retained"
            if panel
            else "Public GPO hearing record, no rights assumed for submitted materials",
            "date_basis": "panel transcript cover" if panel else "hearing date",
            "outlet": "CSIS" if panel else "GovInfo",
            "format": "panel" if panel else "congressional_hearing",
            "caption_type": "publisher_transcript",
        }


def manifest_bytes(root):
    rows = list(records(root))
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def stage(root=RAW, manifest=MANIFEST):
    data = manifest_bytes(root)
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Source or metadata changed since #4965")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("xb") as f:
        f.write(data)
    print(manifest.resolve(), MANIFEST_SHA256)


if __name__ == "__main__":
    stage()
