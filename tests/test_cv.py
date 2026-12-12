import csv

import pandas as pd
import pytest

from decode_predict.cv import folds
from decode_predict.ingest import frozen_ingest
from decode_predict.split import freeze


def test_frozen_ingest(tmp_path, monkeypatch):
    manifest = [
        {"id": str(i), "date": f"2020-01-0{i}", "source": "caption", "sha256": str(i)}
        for i in range(1, 6)
    ]
    with (tmp_path / "manifest.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=manifest[0])
        w.writeheader()
        w.writerows(manifest)
    _, digest = freeze(manifest, tmp_path / "splits.json")

    def ingest(root, cfg):
        assert cfg["sources"] == manifest[:-1]
        return manifest[:-1], []

    monkeypatch.setattr("decode_predict.ingest.ingest", ingest)
    cfg = {"sources": manifest, "split_sha256": digest}
    assert frozen_ingest(None, tmp_path, cfg)[2]["held_out"] == ["5"]
    with pytest.raises(ValueError, match="checksum"):
        frozen_ingest(None, tmp_path, dict(cfg, split_sha256="bad"))


def test_expanding_folds_keep_whole_dates():
    t = pd.DataFrame({"date": list("aabccdefgh")})
    windows = list(folds(t, t.date))
    assert [len(train) for train, _ in windows] == [3, 6, 8]
    for train, valid in windows:
        assert train.date.max() < valid.date.min()
    assert pd.concat([v for _, v in windows]).date.tolist() == list("ccdefgh")
    with pytest.raises(ValueError):
        list(folds(t, list("abcdefg")))
