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

# (adoption, supersession, topic -> {directed proposition: (sign, text locator)})
# Only editions in force at the frozen fit cutoffs. Do not interpolate gaps.
PLATFORMS = {
    "2004-07-27": (
        "2008-08-25",
        {
            LOCAL: {
                "investment in urban schools and hospitals": (
                    1,
                    "Strengthening our cities",
                )
            },
            TAX: {
                "keeping the Bush tax cuts for incomes above $200,000": (
                    -1,
                    "tax cuts / $200,000",
                )
            },
            WAR: {
                "the Bush administration's case for war in Iraq": (
                    -1,
                    "Iraq / case for war",
                )
            },
            SECURITY: {
                "creating a director of national intelligence": (
                    1,
                    "Better intelligence",
                )
            },
            AID: {"humanitarian relief in Africa with the UN": (1, "Africa")},
            PAY: {"raising the minimum wage to $7": (1, "minimum wage / $7")},
        },
    ),
    "2012-09-03": (
        "2016-07-21",
        {
            LOCAL: {
                "neighborhood revitalization initiative": (
                    1,
                    "Neighborhood Revitalization Initiative",
                )
            },
            TAX: {
                "middle class tax cuts": (1, "middle class tax cuts"),
                "tax cuts for the wealthiest at middle class expense": (
                    -1,
                    "tax cuts / wealthiest",
                ),
            },
            WAR: {"ending the Iraq war": (1, "Iraq / ending the war")},
            SECURITY: {"torture": (-1, "torture")},
            AID: {
                "UN and African Union peacekeeping in Africa": (1, "Africa"),
                "development assistance in sub-Saharan Africa": (
                    1,
                    "Advancing Global Development",
                ),
            },
            PAY: {
                "raising and indexing the minimum wage": (1, "minimum wage / inflation")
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


def camp_line(topic, target, cutoff):
    """Ben Affleck's declared Democratic affiliation, documented in March 2004."""
    for start, (end, policies) in PLATFORMS.items():
        if not start <= cutoff < end:
            continue
        url = f"https://www.presidency.ucsb.edu/documents/{start[:4]}-democratic-party-platform"
        if topic not in policies:
            return _forecast(reason="outside policy topics")
        for proposition, (sign, locator) in policies[topic].items():
            if " ".join(str(target).split()).casefold() == proposition.casefold():
                return _forecast(
                    np.eye(3)[sign + 1], source=url, code=f"{proposition} [{locator}]"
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


def _population(q, cutoff, priors):
    if q.anchor_match != "same_item":
        return _forecast(reason="no exact survey item")
    if q.polarity not in (-1, 1):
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


def floor_cv(rows, *, priors=None, subject="ben-affleck"):
    """Same forward TRAIN folds as primary. Optional item links must be host-only."""
    _check_rows(rows)
    fields = ["question_id", "topic", "target"]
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
                "camp-line": camp_line(q.topic, q.target, cutoff)
                if subject == "ben-affleck"
                else _forecast(reason="no declared camp coded for subject"),
            }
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
