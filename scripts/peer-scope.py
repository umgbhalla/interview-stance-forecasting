"""Count candidate shared questions without scraping or fitting any model."""

from pathlib import Path

from decode_predict.peer_scope import scope

if __name__ == "__main__":
    root = Path.home() / "projects/decode-predict/decode-predict/data/external/mediasum"
    scope([root / f"{part}.json" for part in ("train", "validation", "test")])
