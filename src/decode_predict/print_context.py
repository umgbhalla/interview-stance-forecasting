"""Print situation inputs for freeze 01, using US release dates and manifest days."""

from datetime import date

import pyarrow as pa

NUMBERS = "https://www.the-numbers.com/movie/"
# The two BAFTA segments share a project and day but have different interviewers.
PROJECTS = {
    "bafta-2013": ("Argo", "2012-10-12", NUMBERS + "Argo"),
    "c061": ("Chasing Amy", "1997-04-04", NUMBERS + "Chasing-Amy-%281997%29"),
    "c081": ("The Accountant", "2016-10-14", NUMBERS + "Accountant-The"),
    "c116": (
        "Hollywoodland",
        "2006-09-08",
        "https://www.wikidata.org/wiki/Q1138011#P577",
    ),
    "c121": ("State of Play", "2009-04-17", NUMBERS + "State-of-Play"),
    "c129": ("Gone Girl", "2014-10-03", "https://www.wikidata.org/wiki/Q14920425#P577"),
    "c132": (
        "Batman v Superman: Dawn of Justice",
        "2016-03-25",
        "https://www.wikidata.org/wiki/Q14772351#P577",
    ),
    "c147": (
        "The Last Duel",
        "2021-10-15",
        "https://www.the-numbers.com/movies/release-schedule-changes/2020/07/26",
    ),
    "c151": ("Air", "2023-04-05", NUMBERS + "Air-%282023%29"),
}
PROJECTS["c128"] = PROJECTS["bafta-2013"]


def occasion(key, days_to_release):
    if key in {"bafta-2013", "c128"}:
        return "awards_campaign"
    # The reprint gives only a year. Its census month conflicts with the press window.
    if key != "c061" and -30 <= days_to_release <= 60:
        return "press_tour"
    return "other_unknown"


def contexts(rows):
    """Use primary episode IDs pending cross-lane aliases. No question or answer inputs."""
    records = []
    for row in rows:
        key = row["id"].removeprefix("print-")
        title, release, url = PROJECTS[key]
        days = (date.fromisoformat(release) - date.fromisoformat(row["date"])).days
        event = occasion(key, days)
        awards = event == "awards_campaign"
        records.append(
            {
                "appearance_id": row["id"],
                "date": row["date"],
                "medium": "print_qa" if row["format"] == "print_qa" else "junket",
                "occasion": event,
                "occasion_secondary": None,
                "project_promoted": title,
                "initiated_by": "event_driven"
                if awards
                else "unknown"
                if key == "c116"
                else "own_promotion",
                "host_stance_prior": "neutral",
                "trigger_event": None,
                "trigger_date": None,
                "trigger_source": None,
                "appearance_source": row["url"],
                "release_date": release,
                "release_source": url,
                "days_to_release": days,
                "days_since_trigger": None,
                "promotional": event == "press_tour",
            }
        )
    if len(records) != len({r["appearance_id"] for r in records}):
        raise ValueError("Duplicate appearance")
    schema = pa.schema(
        [
            (
                k,
                pa.int64()
                if k.startswith("days_")
                else pa.bool_()
                if k == "promotional"
                else pa.string(),
            )
            for k in records[0]
        ]
    )
    return pa.Table.from_pylist(records, schema=schema)


def date_sources(rows, context):
    """Preserve the freeze-01 date basis separately from the shared context schema."""
    by_id = {r["appearance_id"]: r for r in context.to_pylist()}
    records = []
    for row in rows:
        key = row["id"]
        item = by_id.pop(key)
        if row["date"] != item["date"] or not row["date_basis"].strip():
            raise ValueError("Appearance date or provenance mismatch")
        records.append(
            {
                "appearance_id": key,
                "date": item["date"],
                "date_basis": row["date_basis"],
                "date_is_proxy": key
                not in {"print-bafta-2013", "print-c128", "print-c129"},
                "date_is_approximate": key == "print-c061",
                "release_date_missing": item["release_date"] is None,
            }
        )
    if by_id:
        raise ValueError("Missing appearance date provenance")
    return pa.Table.from_pylist(records)
