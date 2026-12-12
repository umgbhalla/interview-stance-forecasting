"""Freeze 01 context by primary source ID, pending cross-lane reconciliation."""

from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq

from .broadcast import FRESH, OUT, verified_inventory
from .broadcast_train import FABER, KING

# US theatrical releases. Wikidata P577/Q30 when available, US listings
# where the entity has only a festival or non-US date.
FILMS = {
    "broadcast-CNN-30839": (
        "Pearl Harbor",
        "2001-05-25",
        "https://www.wikidata.org/wiki/Q194413#P577",
    ),
    KING: (
        "Gone Baby Gone",
        "2007-10-19",
        "https://catalog.afi.com/Catalog/moviedetails/64281",
    ),
    FRESH: ("Argo", "2012-10-12", "https://www.boxofficemojo.com/calendar/2012-10-12/"),
    "broadcast-CNN-240884": (
        "Gone Girl",
        "2014-10-03",
        "https://www.wikidata.org/wiki/Q14920425#P577",
    ),
}
# Reviewed program metadata only. The initiator and host prior are format
# assumptions. Do not infer the reason for an isolated soundbite.
SITUATIONS = {
    "broadcast-CNN-26624": ("other_unknown", "talk", "unknown", "neutral"),
    "broadcast-CNN-30839": ("press_tour", "junket", "own_promotion", "neutral"),
    "broadcast-CNN-134214": (
        "advocacy",
        "political_news",
        "outlet_initiated",
        "neutral",
    ),
    "broadcast-CNN-149279": (
        "advocacy",
        "political_news",
        "outlet_initiated",
        "neutral",
    ),
    "broadcast-CNN-158908": ("other_unknown", "talk", "unknown", "friendly"),
    "broadcast-CNN-214766": (
        "career_news",
        "late_night",
        "outlet_initiated",
        "friendly",
    ),
    "broadcast-CNN-240884": (
        "political_event",
        "political_news",
        "outlet_initiated",
        "adversarial",
    ),
    "broadcast-CNN-287345": ("sports_fan", "talk", "outlet_initiated", "neutral"),
    FRESH: ("awards_campaign", "talk", "outlet_initiated", "neutral"),
    KING: ("press_tour", "talk", "own_promotion", "neutral"),
    FABER: ("other_unknown", "talk", "event_driven", "neutral"),
}
CASTING = "https://www.dc.com/blog/2013/08/22/ben-affleck-revealed-as-batman-in-warner-bros-pictures-new-super-hero-feature-film-now-slated-to-open-july-17-2015"


def context(row):
    key = row["id"]
    day = date.fromisoformat(row["date"])
    occasion, medium, initiator, prior = SITUATIONS[key]
    project, release, source = FILMS.get(key, (None, None, None))
    delta = (date.fromisoformat(release) - day).days if release else None
    secondary = "press_tour" if key == "broadcast-CNN-240884" else None
    if "press_tour" in (occasion, secondary) and (
        delta is None or not -30 <= delta <= 60
    ):
        raise ValueError("Outside US release window")
    casting = occasion == "career_news"
    trigger = "2013-08-22" if casting else None
    return {
        "appearance_id": key,
        "date": row["date"],
        "medium": medium,
        "occasion": occasion,
        "occasion_secondary": secondary,
        "project_promoted": project,
        "initiated_by": initiator,
        "host_stance_prior": prior,
        "trigger_event": "Batman casting announcement" if casting else None,
        "trigger_date": trigger,
        "trigger_source": CASTING if casting else None,
        "appearance_source": row["url"],
        "release_date": release,
        "release_source": source,
        "days_to_release": delta,
        "days_since_trigger": (day - date.fromisoformat(trigger)).days
        if trigger
        else None,
        "promotional": occasion in {"press_tour", "awards_campaign"},
    }


def write_context(pairs, out=OUT):
    inv = verified_inventory(out)
    ids = {p["appearance_id"] for p in pairs}
    rows = [
        context(r)
        for r in inv["manifest.csv"] + inv["supplement.csv"]
        if r["id"] in ids
    ]
    if len(rows) != len(ids) or {r["appearance_id"] for r in rows} != ids:
        raise ValueError("Unresolved appearances")
    pq.write_table(pa.Table.from_pylist(rows), out / "appearance_context.parquet")


if __name__ == "__main__":
    from .broadcast_train import build

    write_context(build())
