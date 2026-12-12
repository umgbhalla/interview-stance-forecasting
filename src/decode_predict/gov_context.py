"""Stage ECI occasion metadata from the five pinned event records.

No transcript is needed. The registry owner supplies the eventual appearance
keys. Neutral is a format prior for a committee or policy forum, independent
of the conduct of any individual questioner.
"""

from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq

from .gov_sources import MANIFEST, inventory

CANDIDATES = MANIFEST.with_name("appearance_context_candidates.parquet")
SCHEMA = pa.schema(
    [
        ("episode_id", pa.string()),
        ("date", pa.date32()),
        ("date_basis", pa.string()),
        ("source_url", pa.string()),
        ("occasion", pa.string()),
        ("occasion_secondary", pa.string()),
        ("project_promoted", pa.string()),
        ("release_date", pa.date32()),
        ("days_to_release", pa.int32()),
        ("trigger_event", pa.string()),
        ("days_since_trigger", pa.int32()),
        ("initiated_by", pa.string()),
        ("host_stance_prior", pa.string()),
        ("medium", pa.string()),
    ]
)


def candidates(directory=MANIFEST.parent):
    """Only use the primary ECI manifest. Exclude sealed leads and copy links."""
    media = {"congressional_hearing": "testimony", "panel": "talk"}
    rows = [
        {
            "episode_id": r["id"],
            "date": date.fromisoformat(r["date"]),
            "date_basis": r["date_basis"],
            "source_url": r["url"],
            "occasion": "advocacy",
            "initiated_by": "event_driven",
            "host_stance_prior": "neutral",
            "medium": media[r["format"]],
        }
        for r in inventory(directory)["manifest.csv"]
    ]
    return pa.Table.from_pylist(rows, schema=SCHEMA)


if __name__ == "__main__":
    pq.write_table(candidates(), CANDIDATES)
