"""One five-batch d-prime diagnostic, frozen DEV only, without verification calls."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from ..gold_dev import dev_inputs
from . import model
from .combo import OPUS, save
from .full_brief import system_prompt
from .turn import CACHE, FIELDS, ROOT, RULES, prepare, restore_names

DIR = ROOT / "batch-dev"
SLOTS = [f"turn_{i}" for i in range(10)]
SCHEMA = {
    "turns": {
        "type": "array",
        "items": model.request_schema(
            {"slot": {"type": "string", "enum": SLOTS}, **FIELDS}
        ),
    }
}
INSTRUCTIONS = """
You have ten independent interview turns. Return one object per turn, with an empty stances array if none. Do not transfer information or evidence across turns. Read the entire brief. Consider every clause in each answer, including brief and indirect answers. Check each target, sign, quote and attribution against its own passage before returning. Verify completeness and merge repeated statements of the same evaluation within a turn."""


def batch(cfg, rows, system):
    if len(rows) != 10:
        raise ValueError("expected ten turns")
    inputs = {}
    names = {}
    for slot, (k, row) in zip(SLOTS, rows.items(), strict=True):
        text, names[k] = prepare(cfg, row)
        inputs[slot] = json.loads(text.removeprefix(RULES))
    args = (OPUS, json.dumps(inputs, ensure_ascii=False), SCHEMA)
    key = model.request_key(*args, system=system, extended=True)
    out = model.ask(DIR, *args, system=system, extended=True)
    records = out["turns"]
    out = {s.pop("slot"): s for s in records}
    if len(records) != 10 or set(out) != set(SLOTS):
        raise ValueError("missing batch slot")
    result = {}
    for slot, k in zip(SLOTS, rows, strict=True):
        restore_names(out[slot], names[k])
        result[k] = {**out[slot], "request_key": key}
    return result


def main():
    if Path(os.environ["DP_LLM_CACHE"]).resolve() != CACHE.resolve():
        raise ValueError("wrong cache")
    rows, _ = dev_inputs()
    if len(rows) != 50:
        raise ValueError("unexpected DEV")
    cfg = yaml.safe_load(Path("configs/ben-affleck.yaml").read_text())
    system = system_prompt() + INSTRUCTIONS
    DIR.mkdir(exist_ok=True)

    def invoke(i):
        result = batch(cfg, dict(list(rows.items())[10 * i : 10 * i + 10]), system)
        save(DIR / f"{i}.json", result)
        return result

    data = invoke(0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for part in pool.map(invoke, range(1, 5)):
            data.update(part)
    save(DIR / "extract.json", data)


if __name__ == "__main__":
    main()
