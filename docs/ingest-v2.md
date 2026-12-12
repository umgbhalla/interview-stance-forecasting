# Ben Affleck candidate registry, freeze 01

C7 uses the original appearance date. TRAIN ends before 2025-04-17. If any
member of a known tour falls on or after that date, seal the entire tour.
The original split stays fixed. New candidates from January 1 through
April 16 of 2025 require explicit tour review. This batch has none.
Sources without known tour assignments have provisional single-source IDs.

The registry contains 168 TRAIN candidates (47 original, 94 broadcast,
22 print, 5 government) and 31 sealed metadata entries (10 original and
21 leads). The 121 additions are all pre-2025 and cleared for parsing and
question-answer pairing only. These counts precede deduplication.

## Reproduce and verify

Use the private dataset umgbhalla/decode-predict-stage1 revision
`db50746d233b68b208b25c3a266c564308395eb7`. Restore the seven files under
`runs/2026-12-12-dp-data/data/derived/ben-affleck/ingest-v2/freeze-01/`
to the corresponding local path starting at `data/`. With the original
manifest.csv and splits.json in `data/derived/ben-affleck/`, run
`python -m decode_predict.ingest_registry` from the repository root.
The frozen registry SHA256 is
`105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03`.
Change inputs only in a new freeze. See `configs/ingest-v2-01.json`
for manifest digests and `docs/train-artifacts-20261212.csv` for receipts.

Before opening any source, restrict each manifest to its verified IDs.
Check the source bytes against its manifest SHA256 before parsing.

```python
from pathlib import Path
from decode_predict.ingest_registry import approved_ids

root = Path("data/derived/ben-affleck/ingest-v2/freeze-01")
allowed = approved_ids(root / "registry.json", "broadcast", root / "broadcast/manifest.csv")
```

## Pairing handoff

Keep verbatim turns in `data/raw/ben-affleck/ingest-v2/<lane>/turns.parquet`.
Include episode_id, date, turn_id, question_id, question, text (answer),
host_index, answer_index, status and attribution_method. Preserve speaker
labels and offsets in local provenance. Leave missing questions null.
Use publisher_label as primary and caption_excerpt as a separate sensitivity
track. Before assigning final appearance IDs, check same-host or same-show
sources within two days for speaker five-word shingle Jaccard similarity
of at least 0.30. Prefer publisher transcripts for duplicate appearances.
Keep held-out sources sealed. This freeze authorizes no labelling or scoring.
