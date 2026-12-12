# TRAIN label batch handoff

Status is template only. The owner accepted the DEV adjudication, subject to later row-level overrides. TEST scoring of the independent Opus agent is authorized. This template grants no scale authorization. Run `python -m decode_predict.label_manifest` from the project root to regenerate the empty private templates in runs/label-scale. The command never reads a transcript. Use only paired TRAIN turns from the approved registry after the gates clear. Keep caption excerpts marked unverified.

| File in runs/label-scale | Contents |
|---|---|
| manifest.template.json | Empty TRAIN manifest, seed, fraction and maximum batch size |
| batch.template.json | Private assignment record with engine, coder ID, source IDs and hashes |
| blind.schema.json | The seven fields used by the independent Opus coder |
| blind.example.json | One synthetic interview turn |
| coded.schema.json | Expected relation and stance array for each source ID |

## Assignment

Use one unique source_id per complete question and answer turn. Preserve the original episode_id, attribution_method, question_id, date, host_question and answer_turn. Key the outer JSON object by source_id. Keep the original question link for off-target replies. Do not give coders machine labels, reference signs, agreement data or selection status.

`layout(ids)` sorts unique IDs for primary assignment in groups of at most 50. Independently rank all IDs by SHA256 of `dp-labels-20261212-double-v1|source_id`. Use the first 15 percent rounded to nearest whole turn, ties up, for independent second coding. For 2,400 turns this is 48 primary batches and eight second batches covering 360 turns. Use primary/0001/blind.json and second/0001/blind.json and increment the batch number. Assign each second coding to a different qualified engine and a different coder. If only one engine qualifies, leave the cross-engine comparison pending. Record the engine on each labelled turn and each derived stance, outside the blind input. Each coder receives only the blind file and codebook. Keep the source frame hash, role, batch number, file hash, ordered IDs, appearance links and output hash in the coordinator's private manifest.

## Return and reliability

Require exact input/output ID equality and one answer_relation for every passage. Empty stance arrays are valid. Before merging, check that every evidence_span occurs in its own answer and that sign equals the sign of value. Preserve all raw proposals and separate the two coders. Sonnet audit flags must never delete or rewrite the primary labels.

Align independent judgments one to one by passage, target, evaluative dimension and overlapping evidence without looking at sign. Report missing and unmatched stances separately, including turns where only one coder found a stance. `sign_alpha(pairs)` computes nominal Krippendorff alpha on paired pre-adjudication signs and separate one-vs-rest alpha for each sign. Require overall alpha at least 0.67. No expected variation gives undefined alpha and cannot pass the overall gate. Matched alpha alone cannot diagnose omissions. Keep production merge, Parquet export and HF publication closed until the required checks pass.
