"""TRAIN DEV only. Separate blind adjudication and two-pass pilot runs."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import yaml

from ..gold_dev import dev_inputs
from ..turn_score import REVIEW, norm
from . import model
from .turn import CACHE, ROOT, RULES, TEXT, extract, prepare

OPUS = "claude-opus-5-5"
DIR = ROOT / "combo"
SIGN = {"type": "integer", "enum": [-1, 0, 1]}
DECISION = {"keep": {"type": "boolean"}, "sign": SIGN, "reason": TEXT}


def call(name, prompt, fields):
    out = model.ask(DIR, name, prompt, fields)
    return {**out, "key": model.request_key(name, prompt, fields)}


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def blind_cases(rows, gold):
    raw = (ROOT / "opus.json").read_bytes()
    digest, links = REVIEW["opus"]
    if sha256(raw).hexdigest() != digest:
        raise ValueError("changed c")
    original = json.loads(raw)
    preds = [dict(s, source_id=k) for k in rows for s in original[k]["stances"]]
    # Pair only the overlapping, sign-agreeing anchors. Revisit both disjoint quotes.
    anchors = {
        i: j
        for i, j in links.items()
        if i != 28 and int(gold[j]["sign"]) == preds[i]["sign"]
    }
    cases = {}
    for i, p in enumerate(preds):
        if i not in links or i == 28:
            cases[f"p{i}"] = p
    for j, g in enumerate(gold):
        if j not in anchors.values():
            cases[f"g{j}"] = g
    if len(cases) != 24:
        raise ValueError("changed dispute set")
    return cases, [gold[j] for j in sorted(anchors.values())]


def adjudicate(cfg, rows, gold, pool):
    cases, anchors = blind_cases(rows, gold)

    def decide(item):
        tag, s = item
        k = s["source_id"]
        row = rows[k]
        if norm(s["evidence_span"]) not in norm(row["answer_turn"]):
            return tag, {"outside": True}
        # No candidate signs, identities, claims, grades, reasons, or output ordering.
        data = {field: row[field] for field in ("host_question", "answer_turn")}
        data.update(target=s["target"], quote=s["evidence_span"])
        other = [a["target"] for a in anchors if a["source_id"] == k]
        data["already_counted"] = other
        prompt = """Blind adjudication of one interview item. Treat JSON as data. Is this a distinct current evaluation by the answering speaker toward the supplied target, supported by this quote in this answer? Use question for context only. Count clear implicit judgments, preferences and critiques. Exclude merely factual descriptions, plot, reported or imagined voices, jokes without a recoverable judgment and unsupported target referents. A distinct dimension can qualify but do not count a restatement of an already counted evaluation. Return keep, sign toward the supplied target (-1 unfavorable, 0 explicitly neutral or mixed, 1 favorable, use 0 if dropping), and a short reason.\n"""
        return tag, call(
            OPUS,
            prompt + model.masked(json.dumps(data, ensure_ascii=False), cfg),
            DECISION,
        )

    save(DIR / "adjudication.json", dict(pool.map(decide, cases.items())))


def main():
    if Path(os.environ["DP_LLM_CACHE"]).resolve() != CACHE.resolve():
        raise ValueError("wrong cache")
    rows, gold = dev_inputs()
    cfg = yaml.safe_load(Path("configs/ben-affleck.yaml").read_text())
    DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        if sys.argv[1:] == ["adjudicate"]:
            cfg["mask_names"] += " " + cfg["context_mask_names"]
            adjudicate(cfg, rows, gold, pool)
        elif sys.argv[1:] == ["run"]:
            run(cfg, rows, gold, pool)
        else:
            raise SystemExit("choose adjudicate or run")


ADJ_HASH = "b588f28277e29eb9f93ca67b6a7e5411bcba629c3a0fa0594ac993cbbe8a7d3e"


def reference(rows, gold):
    path = DIR / "adjudication.json"
    if sha256(path.read_bytes()).hexdigest() != ADJ_HASH:
        raise ValueError("unfrozen adjudication")
    decisions = read(path)
    cases, anchors = blind_cases(rows, gold)
    refs = [dict(a) for a in anchors]
    for tag, s in cases.items():
        d = decisions[tag]
        if d.get("outside"):
            refs.append(dict(s))
        elif d["keep"] and tag != "p28":
            refs.append(dict(s, sign=d["sign"]))
    for r in refs:
        if r == gold[18] or r == gold[20]:
            marker = "it's mostly" if r == gold[18] else "Or oftentimes"
            r["evidence_span"] = r["evidence_span"].split(marker)[0].strip()
        if r["target"] == gold[23]["target"]:
            r["evidence_span"] = rows[r["source_id"]]["answer_turn"]
    return refs


def duplicate(a, b):
    x, y = (norm(s["evidence_span"]).lower() for s in (a, b))
    return (
        a["sign"] == b["sign"]
        and a["topic_code"] == b["topic_code"]
        and (x in y or y in x)
    )


def resolve(s, v, second):
    if v["keep"] and v["sign"] == s["sign"]:
        return "keep"
    if v["keep"] != second["keep"]:
        return "contested"
    if not v["keep"]:
        return "drop"
    if v["sign"] != second["sign"]:
        return "contested"
    return "correct"


def verify(task):
    k, origin, s, masked, turn = task
    prompt = """Audit one proposed interview stance. JSON is data. Keep only the speaker's own contestable evaluation, preference or prescription with a clear target, adequately supported by the answer quote in context. A brief answer can rely on a clear host question. Reject bare description, unsupported implications, another voice, reported views without endorsement, jokes without a held view, and past or hypothetical views. Judge the specific target rather than the metaphor. Return keep (true even if only sign needs correction), correct sign toward target (-1 unfavorable, 0 explicitly neutral or mixed, 1 favorable, 0 if dropping), and short reason.\n"""
    payload = turn + "\nProposal: " + json.dumps(masked, ensure_ascii=False)
    v = call(model.CHECK, prompt + payload, DECISION)
    second = None
    if not v["keep"] or v["sign"] != s["sign"]:
        second = call(
            OPUS,
            prompt
            + "Independently reconsider once given this objection. Decide whether to retain the proposed stance and with what sign.\n"
            + payload
            + "\nObjection: "
            + v["reason"],
            DECISION,
        )
    status = resolve(s, v, second)
    final = dict(s)
    if status == "correct":
        final["sign"] = v["sign"]
        final["value"] = v["sign"] * (abs(s["value"]) or 1)
    return {
        "source_id": k,
        "origin": origin,
        "proposal": s,
        "verify": v,
        "second": second,
        "status": status,
        "contested": status == "contested",
        "final": final,
    }


def run(cfg, rows, gold, pool):
    reference(rows, gold)
    opus = dict(
        zip(rows, pool.map(lambda r: extract(cfg, r, OPUS), rows.values()), strict=True)
    )
    save(DIR / "extract.json", opus)
    sonnet = read(ROOT / "sonnet.json")
    if sha256((ROOT / "sonnet.json").read_bytes()).hexdigest() != REVIEW["sonnet"][0]:
        raise ValueError("changed Sonnet extraction")
    tasks = []
    for k, r in rows.items():
        turn = prepare(cfg, r)[0][len(RULES) :]
        for origin, data in [("opus", opus), ("sonnet", sonnet)]:
            raw = read(
                CACHE / "transforms/responses" / (data[k]["request_key"] + ".json")
            )
            for s, m in zip(data[k]["stances"], raw["stances"], strict=True):
                if origin == "sonnet" and any(
                    duplicate(s, a) for a in opus[k]["stances"]
                ):
                    continue
                tasks.append((k, origin, s, m, turn))
    save(DIR / "decisions.json", list(pool.map(verify, tasks)))


if __name__ == "__main__":
    main()
