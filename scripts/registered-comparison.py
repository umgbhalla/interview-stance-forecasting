"""Verify TRAIN-only by default. The terminal mode needs both releases."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import pandas as pd

from decode_predict.host_eval import sha
from decode_predict.terminal_eval import (
    LABELS,
    WINDOWS,
    align,
    evaluate,
    forecast,
    questions,
    require,
)

# Remains disabled until both board releases are independently verified.
OWNER_RELEASE = None
OCCASION_RELEASE = "71d25e5a8f93b944eb11d505476433c64d1722e604b814b0e4fb9abd905dbcf1"
CROSSWALK = "5304001e4b596ec8c2c038e43e777ab458f16b8e05f6e42e2d4c54ab96e266c3"
REG = Path("reports/prereg")
PINS = {
    "README.md": "ebe676f418fa8a95c784fa1137845af095293ae8b45a4f530b9ebf76b32e222f",
    "train-fit.json": "d3fd3ad010d1d5d2590441d477cdc57d9ee696631b1880be68a87497ea0aa626",
    "refit.py": "2465af15e8485e760fa69b1a75b9b028a708cf84e34be8fb01c9d27bc93002ca",
}
PAIRING = "7dbd4325c3413c1df39176ce842304635a9a24a1ff64d0a06fd0bfc87cd41756"
TOPICS = "7235b2b57008a8984d1a4b0d0ef438bb5f071195bd30d8323dc1b0ee1ddfb4e0"
OUTCOMES = "9cdeab815e7c35608d7ca4b52cbbc94cda22545ec83141b5e51406ce10bd4d1e"
OUTPUT = Path("runs/registered-comparison")
EXPECTED = {"W_A": (5, 14, 11, 4), "W_B": (168, 154, 119, 86)}


def registered_train(scale, folder, topics):
    require(all(sha(REG / k) == v for k, v in PINS.items()), "Registration changed")
    original = run_path(str(REG / "refit.py"))["main"]
    assign = original.__globals__["assign_topics"]
    saved = []

    def capture(rows, final):
        fitted = assign(rows, final)
        saved.append(fitted)
        return fitted

    original.__globals__["assign_topics"] = capture
    receipt = original(scale, folder, topics)
    require(
        receipt == json.loads((REG / "train-fit.json").read_text()),
        "Unexpected TRAIN state",
    )
    return saved[0]


def run_once(train, manifest, release, occasions, occasion_sha, approval):
    require(
        OWNER_RELEASE is not None
        and approval == OWNER_RELEASE
        and OCCASION_RELEASE is not None
        and occasion_sha == OCCASION_RELEASE,
        "Require owner and occasion releases",
    )
    require(not OUTPUT.exists(), "One-look directory already exists")
    topic = release / "host-topics-sealed.json"
    labels = release / "labels-sealed.parquet"
    require(
        sha(manifest) == PAIRING
        and sha(topic) == TOPICS
        and sha(occasions) == occasion_sha,
        "Changed pre-answer inputs",
    )
    coverage = json.loads(manifest.read_text())["coverage"]
    require(
        len(coverage) == 31 and len({s["episode_id"] for s in coverage}) == 31,
        "Source coverage mismatch",
    )
    cross = occasions.with_name("occasion-sealed-episodes.parquet")
    require(sha(cross) == CROSSWALK, "Changed occasion crosswalk")
    keys = ["episode_id", "appearance_id", "date"]
    lookup = pd.read_parquet(cross, columns=[*keys, "occasion"])
    paired = pd.DataFrame([r for r in coverage if r["status"] == "paired"])[keys]
    require(
        len(lookup) == len(paired) == 10
        and len(lookup.merge(paired, on=keys, validate="one_to_one")) == 10,
        "Episode mismatch",
    )
    occ = pd.read_parquet(occasions, columns=["appearance_id", "date", "occasion"])
    require(
        len(
            lookup.merge(
                occ, on=["appearance_id", "date", "occasion"], validate="many_to_one"
            )
        )
        == 10,
        "Occasion mismatch",
    )
    q = questions(coverage, pd.DataFrame(json.loads(topic.read_text())), occ)
    require(
        q.groupby("window").size().to_dict() == {"W_A": 5, "W_B": 168},
        "Unexpected question coverage",
    )
    pred = forecast(train, q)
    # Forecasts are complete before any access to the outcome file.
    require(sha(labels) == OUTCOMES, "Changed outcomes")
    raw = pd.read_parquet(labels, columns=LABELS)
    rows = align(pred, raw)
    counts = {}
    for name in WINDOWS:
        all_q = q.loc[q.window.eq(name)]
        proposals = raw.loc[raw.window.eq(name)]
        kept = rows.loc[rows.window.eq(name)]
        require(
            (len(all_q), len(proposals), len(kept), kept.question_id.nunique())
            == EXPECTED[name],
            "Unexpected eligibility totals",
        )
        counts[name] = {
            "paired_questions": len(all_q),
            "proposed": len(proposals),
            "excluded": len(proposals) - len(kept),
            "no_proposals": len(all_q) - proposals.question_id.nunique(),
            "no_eligible": len(all_q) - kept.question_id.nunique(),
            "weak": int(kept.confidence.eq("weak").sum()),
            "missing_host_topic": int(
                all_q.loc[all_q.question_id.isin(kept.question_id), "ref_topic_parent"]
                .eq("missing")
                .sum()
            ),
        }
    # Claim the only evaluation before calculating any loss. Never overwrite.
    OUTPUT.mkdir(exist_ok=False)
    pins = {
        "approval_post": approval,
        "registration": PINS,
        "pairing": PAIRING,
        "topics": TOPICS,
        "outcomes": OUTCOMES,
        "occasion": occasion_sha,
        "crosswalk": CROSSWALK,
        "runner": sha(Path(__file__)),
        "evaluator": sha(Path("src/decode_predict/terminal_eval.py")),
    }
    (OUTPUT / "inputs.json").write_text(
        json.dumps(pins, sort_keys=True, indent=2) + "\n"
    )
    result = {"coverage": counts, "scores": evaluate(rows)}
    (OUTPUT / "result.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(sha(OUTPUT / "result.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["scale", "folder", "topics"]:
        parser.add_argument("--" + key, required=True, type=Path)
    sub = parser.add_subparsers(dest="mode")
    terminal = sub.add_parser("one-look")
    for key in ["manifest", "release", "occasions"]:
        terminal.add_argument("--" + key, required=True, type=Path)
    terminal.add_argument("--occasion-sha", required=True)
    terminal.add_argument("--approval-post", type=int, required=True)
    args = parser.parse_args()
    train = registered_train(args.scale, args.folder, args.topics)
    if args.mode == "one-look":
        run_once(
            train,
            args.manifest,
            args.release,
            args.occasions,
            args.occasion_sha,
            args.approval_post,
        )
    else:
        print("TRAIN receipt verified")
