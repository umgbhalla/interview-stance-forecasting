"""Local MediaSum scope screen. No stance labels, identity inference or panel fit."""

import json
import re
from collections import Counter, defaultdict
from datetime import date

# Named CNN hosts with issue questions in the Affleck inventory. Ambiguous
# surnames need a full presenter label in that transcript or the named show.
HOSTS = {
    "KING": "LARRY KING",
    "CARLSON": "TUCKER CARLSON",
    "BEGALA": "PAUL BEGALA",
    "NOVAK": "ROBERT NOVAK",
    "CARVILLE": "JAMES CARVILLE",
    "AMANPOUR": "CHRISTIANE AMANPOUR",
    "LEMON": "DON LEMON",
}
# A match needs the issue and a question about the same dimension.
CUES = {
    "kerry-speech-pressure": (r"\bkerry\b", r"\bpressure\b", r"clinton|speech"),
    "kerry-performance-advice": (r"\bkerry\b", r"advice|advise"),
    "iraq-democratic-position": (r"\biraq\b", r"democrat", r"debate|stand|position"),
    "congo-motivation": (r"\bcongo\b", r"why|take up|interested"),
    "congo-local-partnership": (r"\bcongo\b", r"community.based|partnership"),
    "congo-presidential-meeting": (r"\bcongo\b", r"kabila|kagame", r"say|tell|ask"),
    "congo-us-attention": (r"\bcongo\b", r"attention|addressed", r"u\.s\.|america"),
    "bush-performance": (r"\bbush\b", r"approve|performance|doing a good job"),
    "iraq-war-worth": (r"\biraq\b", r"worth|mistake|justified"),
    "personal-tax-cut": (r"your tax cut", r"charity|contribute|give back"),
    "running-for-office": (r"\b(run|running) for (public )?office\b", r"\byou\b"),
}
RULES = {
    key: [re.compile(x, re.IGNORECASE) for x in rules] for key, rules in CUES.items()
}
TERMS = re.compile(r"\b(iraq|bush|kerry|congo)\b", re.IGNORECASE)


def _name(label):
    return re.sub(
        r"^(?:MR|MS|MRS|DR|SEN|REP|GOV)\.? +",
        "",
        label.upper().split(",")[0].split("(")[0].strip(),
    ).strip()


def pairs(doc):
    """Adjacent interviewer question and named respondent. No guest text matching."""
    names = [_name(s) for s in doc["speaker"]]
    if len(names) != len(doc["utt"]):
        raise ValueError("misaligned MediaSum turns")
    program = doc["program"].upper()
    aliases = defaultdict(set)
    for name in names:
        if re.fullmatch(
            r"[A-Z][A-Z'\-]+(?: [A-Z][A-Z'\-]+){1,3}", name
        ) and not re.search(
            r"UNKNOWN|UNIDENTIFIED|VIDEO|CLIP|REPORTER|ANNOUNCER|VOICE|CALLER|CROSSTALK",
            name,
        ):
            aliases[name.split()[-1]].add(name)
    present = set(names)
    for i, guest in enumerate(names[1:]):
        host = names[i]
        surname = host.split()[-1] if host else ""
        full = HOSTS.get(surname)
        if not full or host not in {surname, full}:
            continue
        if (
            full not in present
            and full not in program
            and not (
                "CROSSFIRE" in program
                and surname in {"BEGALA", "CARVILLE", "NOVAK", "CARLSON"}
            )
        ):
            continue
        question = doc["utt"][i]
        if "?" not in question or re.search(
            r"VIDEO CLIP|BEGIN CLIP|END CLIP",
            question + " " + doc["speaker"][i + 1],
            re.IGNORECASE,
        ):
            continue
        if not doc["utt"][i + 1].strip():
            continue
        if guest == "B. AFFLECK":
            guest = "BEN AFFLECK"
        elif " " not in guest:
            if len(aliases[guest]) != 1:
                continue
            guest = next(iter(aliases[guest]))
        elif guest not in aliases[guest.split()[-1]]:
            continue
        if guest == full:
            continue
        # Drop introductions or narration after the final question.
        question = question[: question.rfind("?") + 1]
        for issue in set(TERMS.findall(question.lower())):
            yield guest, full, "issue", issue
        for key, patterns in RULES.items():
            if all(p.search(question) for p in patterns):
                yield guest, full, "cue", key


def scope(paths):
    seen = set()
    counts = Counter()
    links = defaultdict(set)
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                doc = json.loads(line)
                if doc["id"] in seen:
                    continue
                seen.add(doc["id"])
                try:
                    day = date(*map(int, str(doc["date"]).split("-")))
                except (ValueError, TypeError):
                    counts["undated"] += 1
                    continue
                if day >= date(2025, 4, 17):
                    continue
                counts["dated"] += 1
                if not any(
                    h in doc["program"].upper() for h in ("CROSSFIRE", *HOSTS.values())
                ) and not any(_name(s) in HOSTS.values() for s in doc["speaker"]):
                    continue
                counts["host_docs"] += 1
                for guest, host, kind, key in pairs(doc):
                    links[kind, host, key].add(guest)
    print("Documents", len(seen), dict(counts))
    for kind in ["issue", "cue"]:
        common = defaultdict(set)
        for (group, host, key), guests in sorted(links.items()):
            if kind != group or "BEN AFFLECK" not in guests:
                continue
            print(kind, host, key, len(guests) - 1)
            for peer in guests - {"BEN AFFLECK"}:
                common[peer].add(key)
        print(
            kind,
            "distinct overlaps",
            dict(sorted(Counter(map(len, common.values())).items())),
        )
        print(kind, "at least five", sum(len(keys) >= 5 for keys in common.values()))
