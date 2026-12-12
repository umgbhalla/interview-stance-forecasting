"""C9 TRAIN floors. Only question-side information selects external positions."""

from dataclasses import dataclass
from datetime import date
from hashlib import sha256

import numpy as np
import pandas as pd

from .cv import folds
from .primary import KEYS, _check_rows

PROBS = ["p_neg", "p_zero", "p_pos"]
LOCAL = "Community and local development"
TAX = "Public spending and taxation"
WAR = "War and military intervention"
SECURITY = "National security and intelligence"
AID = "International aid and human rights"
PAY = "Fair pay and economic opportunity"

# (adoption, supersession, topic -> {directed proposition: (CAP code, sign, text locator)})
# Only editions in force at the frozen fit cutoffs. Do not interpolate gaps.
PLATFORMS = {
    "2004-07-27": (
        "2008-08-25",
        {
            LOCAL: {
                "investment in urban schools and hospitals": (
                    "P14",
                    1,
                    "Strengthening our cities",
                )
            },
            TAX: {
                "keeping the Bush tax cuts for incomes above $200,000": (
                    "P01.107",
                    -1,
                    "tax cuts / $200,000",
                )
            },
            WAR: {
                "the Bush administration's case for war in Iraq": (
                    "P16.1619",
                    -1,
                    "Iraq / case for war",
                )
            },
            SECURITY: {
                "creating a director of national intelligence": (
                    "P16.1603",
                    1,
                    "Better intelligence",
                )
            },
            AID: {
                "humanitarian relief in Africa with the UN": ("P19.1901", 1, "Africa")
            },
            PAY: {"raising the minimum wage to $7": ("P05", 1, "minimum wage / $7")},
        },
    ),
    "2012-09-03": (
        "2016-07-21",
        {
            LOCAL: {
                "neighborhood revitalization initiative": (
                    "P14",
                    1,
                    "Neighborhood Revitalization Initiative",
                )
            },
            TAX: {
                "middle class tax cuts": ("P01.107", 1, "middle class tax cuts"),
                "tax cuts for the wealthiest at middle class expense": (
                    "P01.107",
                    -1,
                    "tax cuts / wealthiest",
                ),
            },
            WAR: {"ending the Iraq war": ("P16.1619", 1, "Iraq / ending the war")},
            SECURITY: {"torture": ("P19.1925", -1, "torture")},
            AID: {
                "UN and African Union peacekeeping in Africa": (
                    "P16.1602",
                    1,
                    "Africa",
                ),
                "development assistance in sub-Saharan Africa": (
                    "P19.1901",
                    1,
                    "Advancing Global Development",
                ),
            },
            PAY: {
                "raising and indexing the minimum wage": (
                    "P05",
                    1,
                    "minimum wage / inflation",
                )
            },
        },
    ),
}


def _forecast(probs=None, *, reason="", source="", code="", stance=None):
    if probs is None:
        return dict.fromkeys(PROBS, np.nan) | {
            "pred_sign": 3,
            "pred_stance": np.nan,
            "abstention_reason": reason,
            "source": source,
            "code": code,
        }
    sign = int(np.argmax(probs)) - 1
    return dict(zip(PROBS, probs, strict=True)) | {
        "pred_sign": sign if stance is None else int(np.sign(stance)),
        "pred_stance": sign if stance is None else stance,
        "abstention_reason": "",
        "source": source,
        "code": code,
    }


def camp_line(topic, target, cutoff, *, bank=False):
    """Ben Affleck's declared Democratic affiliation, documented in March 2004."""
    if bank and not str(topic).startswith("P"):
        return _forecast(reason="outside policy topics")
    for start, (end, policies) in PLATFORMS.items():
        if not start <= cutoff < end:
            continue
        url = f"https://www.presidency.ucsb.edu/documents/{start[:4]}-democratic-party-platform"
        if not bank and topic not in policies:
            return _forecast(reason="outside policy topics")
        text = " ".join(str(target).split()).casefold()
        for legacy, items in policies.items():
            for proposition, (cap, sign, locator) in items.items():
                matches = topic in (cap, cap.split(".")[0]) if bank else topic == legacy
                if matches and text == proposition.casefold():
                    return _forecast(
                        np.eye(3)[sign + 1],
                        source=url,
                        code=f"{cap} {proposition} [{locator}]",
                    )
        return _forecast(reason="no exact policy proposition", source=url)
    return _forecast(reason="no platform edition coded for cutoff")


@dataclass(frozen=True)
class Population:
    """One published sign distribution per linked survey item and vintage."""

    survey: str
    variable: str
    published: str
    source: str
    p_neg: float
    p_zero: float
    p_pos: float

    def __post_init__(self):
        p = np.array([self.p_neg, self.p_zero, self.p_pos])
        if (
            self.survey not in {"GSS", "ANES", "Pew"}
            or not self.variable.strip()
            or not self.source.strip()
            or date.fromisoformat(self.published).isoformat() != self.published
            or not (p >= 0).all()
            or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError("invalid published population distribution")


def seed_priors():
    """Sign counts in canonical positive framing. See docs/host-ladder.md."""
    # Archive availability is known to the month, so use the end of September.
    gss = "https://web.pdx.edu/~stipakb/download/Data/gss2002codebook.html"
    counts = {
        "aid": ("NATAID", 860, 365, 88),
        "military": ("CONARMY", 63, 343, 492),
        "press": ("CONPRESS", 382, 425, 92),
        "permit": ("GUNLAW", 179, 0, 737),
        "tax": ("TAX", 9, 345, 546),
        "ideology": ("POLVIEWS", 47 + 143 + 159, 522, 209 + 210 + 41),
    }
    priors = {}
    for key, (variable, neg, zero, pos) in counts.items():
        total = neg + zero + pos
        priors[key] = [
            Population(
                "GSS",
                variable,
                "2003-09-30",
                gss,
                neg / total,
                zero / total,
                pos / total,
            )
        ]
    # Pew Q.B4 k.F2 p.147, exclude 3% DK/refused, retain the 9% mixed.
    priors["entertainment"] = [
        Population(
            "Pew",
            "Q.B4 k.F2",
            "2015-11-23",
            "https://assets.pewresearch.org/wp-content/uploads/sites/5/2015/11/11-23-2015-Governance-release.pdf#page=147",
            56 / 97,
            9 / 97,
            32 / 97,
        )
    ]
    return priors


def _population(q, cutoff, priors):
    if pd.isna(q.anchor_match) or q.anchor_match != "same_item":
        return _forecast(reason="no exact survey item")
    if pd.isna(q.polarity) or q.polarity not in (-1, 1):
        raise ValueError("expected item polarity +1 or -1")
    available = [v for v in priors.get(q.item_id, ()) if v.published <= cutoff]
    if not available:
        return _forecast(reason="no published prior at cutoff")
    latest = max(v.published for v in available)
    (v,) = [v for v in available if v.published == latest]
    p = [v.p_neg, v.p_zero, v.p_pos]
    return _forecast(
        p[:: int(q.polarity)],
        source=v.source,
        code=f"{q.item_id} {v.survey} {v.variable} {latest} polarity {q.polarity}",
    )


def policy_eligibility(rows):
    """Use both reviewed fields. Missing or inconsistent codes cannot open B2."""
    prefix = "ref_" if "ref_is_policy" in rows else ""
    flag = rows[prefix + "is_policy"].astype("string").str.lower()
    parent = rows[prefix + "topic_parent"].astype("string")
    leaf = rows[prefix + "topic_leaf"].astype("string")
    return (
        (
            flag.isin(["yes", "true"])
            & parent.str.fullmatch(r"P[0-9]{2}")
            & leaf.str.fullmatch(r"P[0-9]{2}(?:\.[0-9]+)?")
            & leaf.str.split(".", regex=False).str[0].eq(parent)
        )
        .fillna(False)
        .astype(bool)
    )


def floor_cv(rows, *, priors=None, subject="ben-affleck"):
    """Same forward TRAIN folds as primary. Optional item links must be host-only."""
    _check_rows(rows)
    reviewed = "ref_is_policy" in rows or "is_policy" in rows
    if reviewed:
        leaf = "ref_topic_leaf" if "ref_is_policy" in rows else "topic_leaf"
        rows = rows.assign(
            policy_eligible=policy_eligibility(rows),
            topic_code=rows[leaf],
            # Only a separately supplied directed host proposition can specify
            # an action. A target type or the coder's free text cannot.
            target_text=rows.get("policy_proposition", ""),
        )
    bank = "topic_code" in rows
    topic = "topic_code" if bank else "topic"
    target = "target_text" if bank and "target_text" in rows else "target"
    fields = ["question_id", topic, target]
    if reviewed:
        fields.append("policy_eligible")
    if priors is None and {"item_id", "anchor_match", "polarity"}.issubset(rows):
        priors = seed_priors()
    if priors is not None:
        fields.extend(["item_id", "anchor_match", "polarity"])
    if rows[fields].drop_duplicates().question_id.duplicated().any():
        raise ValueError("conflicting question inputs")
    parts = []
    for fold, (fit, valid) in enumerate(folds(rows, rows.date, min_train_dates=5), 1):
        cutoff = pd.Timestamp(fit.date.max()).date().isoformat()
        rates = fit.groupby("stance").weight.sum().reindex(range(-2, 3), fill_value=0)
        p = (
            np.array([rates[-2] + rates[-1], rates[0], rates[1] + rates[2]])
            / rates.sum()
        )
        levels = [
            -2 if rates[-2] > rates[-1] else -1,
            0,
            2 if rates[2] > rates[1] else 1,
        ]
        forecasts = []
        for q in valid[fields].drop_duplicates().itertuples():
            # Break uniform ties reproducibly without episode order or labels.
            draw = int.from_bytes(
                sha256(f"B0:{q.question_id}".encode()).digest(), "big"
            )
            models = {
                "chance": _forecast(
                    [1 / 3] * 3, stance=(draw % 3 - 1) * (1 + draw // 3 % 2)
                ),
                "train-prior": _forecast(p, stance=levels[p.argmax()]),
                "camp-line": camp_line(
                    getattr(q, topic), getattr(q, target), cutoff, bank=bank
                )
                if subject == "ben-affleck"
                else _forecast(reason="no declared camp coded for subject"),
            }
            if reviewed:
                if not q.policy_eligible:
                    models["camp-line"] = _forecast(
                        reason="outside reviewed policy scope"
                    )
                models["camp-line"]["policy_eligible"] = q.policy_eligible
            if priors is not None:
                models["population"] = _population(q, cutoff, priors)
            for name, forecast in models.items():
                forecasts.append(
                    dict(question_id=q.question_id, model=name, **forecast)
                )
        parts.append(
            valid[KEYS]
            .merge(pd.DataFrame(forecasts), on="question_id")
            .assign(fold=fold, fit_end=fit.date.max())
        )
    return pd.concat(parts, ignore_index=True)
