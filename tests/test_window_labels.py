import json
from hashlib import sha256

import pytest

from decode_predict import window_labels as w


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return sha256(path.read_bytes()).hexdigest()


def test_synthetic_package(tmp_path, monkeypatch, capsys):
    files = []
    coverage = []
    for window, sizes in [("W_A", [5]), ("W_B", [50, 50, 50, 18])]:
        links = []
        for i, n in enumerate(sizes, 1):
            folder = f"{window}/batch-{i:03d}"
            label = tmp_path / "sealed-label" / folder
            ids = [f"{window}-{i}-{j}" for j in range(n)]
            questions = [{"question_id": k} for k in ids]
            blind = {
                k: {
                    "source_id": k,
                    "question_id": k,
                    "episode_id": window,
                    "date": "2026-01-01",
                    "attribution_method": "synthetic",
                    "answer_turn": "example",
                }
                for k in ids
            }
            links.extend({"turn_id": k, "question_id": k} for k in ids)
            for kind, name, raw in [
                ("label-scale", "blind.json", blind),
                ("host-topic", "questions.json", questions),
            ]:
                path = f"{window}/{kind}/batch-{i:03d}/{name}"
                files.append(
                    {"path": path, "count": n, "sha256": write(tmp_path / path, raw)}
                )
            write(
                tmp_path / "sealed-topic" / folder / "final.json",
                [
                    r | {"topic_code": "A01", "parent_code": "", "source": "agree"}
                    for r in questions
                ],
            )
            proposal = {
                "value": 1,
                "sign": 1,
                "mode": "own",
                "off_target": False,
                "topic_code": "A01",
                "target": "example",
                "claim": "example",
                "evidence_span": "example",
            }
            write(
                label / "opus_v1.json",
                {k: {"answer_relation": "reply", "stances": [proposal]} for k in ids},
            )
            for v in range(1, 4):
                write(
                    label / f"votes{v}.json",
                    [
                        {"source_id": k, "stance_n": 1, "real_stance": "yes", "sign": 1}
                        for k in ids
                    ],
                )
        coverage.append(
            {
                "episode_id": window,
                "appearance_id": window,
                "window": window,
                "status": "paired",
                "links": links,
            }
        )
    coverage.extend([{"status": "unreadable"}] * 29)
    digest = write(tmp_path / "manifest.json", {"coverage": coverage})
    monkeypatch.setattr(w, "PAIRING", digest)
    monkeypatch.setattr(
        w,
        "INDEX",
        write(
            tmp_path / "blind-index.json", {"manifest_sha256": digest, "files": files}
        ),
    )
    df, hosts, receipt = w.assemble(tmp_path, tmp_path)
    assert set(df.split) == {"W_A", "W_B"}
    assert len(df) == len(hosts) == 173
    assert hosts[0]["parent_code"] == "A01"
    assert receipt["counts"]["W_A"]["eligible_stances"] == 5
    assert receipt["counts"]["W_B"]["eligible_questions"] == 168
    w.publish(df, hosts, receipt, tmp_path / "out")
    assert set(json.loads(capsys.readouterr().out)) == {"sha256", "counts"}
    with pytest.raises(FileExistsError):
        w.publish(df, hosts, receipt, tmp_path / "out")
    write(tmp_path / files[0]["path"], {})
    with pytest.raises(ValueError, match="changed input"):
        w.assemble(tmp_path, tmp_path)


def test_duplicates():
    label = {"sign": 1, "value": 1, "verified_value": 1, "stance_id": "a"}
    with pytest.raises(ValueError, match="duplicate"):
        w.frames([], [label, label], [])
