"""Stage only the two frozen, coded episode crosswalks for public release v2."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from decode_predict.occasion import MEDIA, OCCASIONS, STYLES

INPUTS = {
    "train": (
        Path("data/derived/ben-affleck/occasion-v1-episodes.parquet"),
        "de518a9f8a7b74345895935c3d8715ad379670157954db3c1e3eadfdeb8eefb8",
    ),
    "sealed": (
        Path("runs/terminal-occasion/occasion-sealed-episodes.parquet"),
        "5304001e4b596ec8c2c038e43e777ab458f16b8e05f6e42e2d4c54ab96e266c3",
    ),
}
IDS = ["episode_id", "appearance_id"]
CODES = {"occasion": OCCASIONS, "medium": MEDIA, "host_stance_prior": STYLES}
FIELDS = [*IDS, "date", *CODES]


def export(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected crosswalk digest for {path.name}")
    rows = pd.read_parquet(BytesIO(raw), columns=FIELDS)
    if rows.isna().any().any() or not rows.episode_id.is_unique:
        raise ValueError("Incomplete or duplicate episode")
    for key in IDS:
        if not rows[key].str.fullmatch(r"[A-Za-z0-9_.:-]{1,40}").all():
            raise ValueError(f"Invalid {key}")
    if not rows.date.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
        raise ValueError("Invalid date")
    for key, codes in CODES.items():
        if not rows[key].isin(codes).all():
            raise ValueError(f"Invalid {key}")
    payload = rows.to_csv(index=False, lineterminator="\n").encode("ascii")
    pd.testing.assert_frame_equal(rows, pd.read_csv(BytesIO(payload), dtype=str))
    return payload


if __name__ == "__main__":
    out = Path("runs/public-occasion-v2")
    files = {split: export(*args) for split, args in INPUTS.items()}
    out.mkdir(parents=True, exist_ok=True)
    for split, payload in files.items():
        target = out / f"occasion-{split}.csv"
        target.write_bytes(payload)
        print(sha256(target.read_bytes()).hexdigest(), target)
