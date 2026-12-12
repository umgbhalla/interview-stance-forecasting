"""The data lane may transform evidence, never predict a stance without it."""

import json
from types import SimpleNamespace

import huggingface_hub
import pytest
import yaml

from decode_predict import cli
from decode_predict.transform import model, pipeline


@pytest.mark.parametrize("legacy", [False, True])
def test_transform_stops_model_access_after_extraction(tmp_path, monkeypatch, legacy):
    monkeypatch.chdir(tmp_path)
    subject = tmp_path / "test.yaml"
    subject.write_text(
        yaml.safe_dump(
            {
                "subject": "test",
                "topics": [str(i) for i in range(30)],
                "split_sha256": "sha",
                "split_receipt": 1,
                "dataset": "private/test",
            }
        )
    )
    root = tmp_path / "data/raw/test"
    root.mkdir(parents=True)
    out = tmp_path / "data/derived/test"
    out.mkdir(parents=True)
    probe = out / "probe.parquet"
    if legacy:
        probe.write_bytes(b"reference only")

    manifest = [{"id": "e", "url": "example", "source": "publisher_label"}]
    split = {"train": ["e"], "held_out": ["future"]}
    (out / "splits.json").write_text(json.dumps(split))
    monkeypatch.setattr(
        cli, "frozen_ingest", lambda *args: (manifest, [], split, "sha")
    )
    monkeypatch.setattr(pipeline, "run_extraction", lambda *args: ([], [], [], []))
    monkeypatch.setattr(pipeline, "embed", lambda _: [])
    monkeypatch.setattr(pipeline, "audit_sheet", lambda *args: None)
    monkeypatch.setattr(pipeline, "write_tracks", lambda *args: None)
    monkeypatch.setattr(
        model, "client", lambda: pytest.fail("Unexpected provider call")
    )
    # The transform is stubbed above, so no T1/T3/T4 files exist for reporting.
    reports = []
    monkeypatch.setattr(
        "decode_predict.report.train_report", lambda *args: reports.append(args)
    )
    uploaded = []

    def upload(**kwargs):
        uploaded.extend(kwargs["allow_patterns"])

    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: SimpleNamespace(
            dataset_info=lambda _: SimpleNamespace(private=True), upload_folder=upload
        ),
    )
    cli.run(subject, True)
    assert len(reports) == 1
    assert (probe.read_bytes() if probe.exists() else None) == (
        b"reference only" if legacy else None
    )
    assert set(uploaded) == {"manifest.csv", "splits.json"} | {
        f"{prefix}{name}.parquet"
        for prefix in ("", "publisher/")
        for name in ("t1", "t2", "t3", "t4", "topic_axes")
    }
