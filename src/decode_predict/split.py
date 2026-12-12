import json
from hashlib import sha256


def freeze(manifest, path, held=None):
    rows = sorted(manifest, key=lambda r: (r["date"], r["id"]))
    cuts = [i for i in range(1, len(rows)) if rows[i - 1]["date"] < rows[i]["date"]]
    i = min(cuts, key=lambda j: abs(j - 0.8 * len(rows)))
    if held:
        i = len(rows) - len(held)
        if i not in cuts or [r["id"] for r in rows[i:]] != held:
            raise ValueError("Training extension crosses frozen cutoff")
    data = {
        "train": [r["id"] for r in rows[:i]],
        "held_out": [r["id"] for r in rows[i:]],
        "sha256": {r["id"]: r["sha256"] for r in rows},
    }
    raw = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes() != raw:
        raise ValueError("Frozen split or episode contents changed")
    return data, sha256(raw).hexdigest()
