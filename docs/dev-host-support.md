# Ben Affleck · provisional DEV question support

For wiring checks only. This separate projection preserves the four
overlapping reference classifications from the typed TRAIN snapshot.
I reviewed the other 46 questions using the host wording alone and the v3
bank. The classifications are provisional and lack independent adjudication.
Seven private-scope questions and twelve unresolved or interview-management
questions are excluded. Caption attribution remains unverified.

Run from the lane root with the approved host-only export and cached BGE.

```sh
HF_HUB_OFFLINE=1 python -m decode_predict.dev_questions "$LABELS_LANE"
```

The script checks the 50 DEV IDs, split hashes, question IDs, episode dates
and topic hierarchy. It uses the original host wording for BGE and word
counts across all 31 included questions. Format is a title-based heuristic.
No answer text, answer topics or stance labels enter the script. Only IDs,
codes and features are exported. Do not mix these vectors with the earlier
typed-placeholder vectors or overwrite the registered TRAIN inputs.

The output data/derived/ben-affleck/dev-host-features.parquet has SHA256
890b7a76595603befbdffd042607831033cba3eadf48a82ebad504bd93348970.
The independent DEV outcome file dev-c-sign.csv with SHA256
8bc50788d36160708668412d654dcee2f3fe820242c50dfff4d0a6336de46d02
joins on source_id and question_id. Counting IDs only after the projection
was fixed gave 28 of 38 records and 15 of 24 questions on nine dates.
Publisher long-form has six dates, publisher news or politics has two and
caption unknown has one. None reaches eight dates. Report support only.
P5 also lacks 30 verified shared canonical items. Do not substitute
topic overlap, lexical cues or unverified retrieval candidates.
