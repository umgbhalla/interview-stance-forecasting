# Training tracks and topic boundaries

Use `data/derived/ben-affleck/publisher/` as the primary track. It contains
294 publisher-labelled records, 588 axis rows and 294 questions. Use the
parent directory for the comparison with 57 caption excerpts included.
Both tracks use the parent manifest and frozen split. The transformation
pipeline only labels supplied evidence. Historical `probe.parquet` files
contain no-transcript LLM guesses from earlier runs. Keep them as reference
material outside prediction and evaluation. The pipeline no longer creates
or publishes them.
Select eligible training dates by track before constructing folds. Never
read held-out answers for these comparisons.

T1, T3 and T4 carry `attribution_method` from the manifest. Values are
`publisher_label` and `caption_excerpt`. Synthetic fixtures use `synthetic`.
T2 and topic axes are aggregates rebuilt separately. The publisher track
also recomputes nearest neighbors among earlier publisher records. Filtering
the combined T4 alone would leave two publisher questions linked to captions.
For cross-validation, rebuild all histories and links inside each fold.

## Candidate topic definitions

The active labels remain v2 during review of the 50 records in board post
4552. Preserve the original audit.csv, including any reviewer edits.
The `topic_boundaries` section in configs/ben-affleck.yaml defines revision
2.1. The original eleven disagreements were all distinct pairs. Post 4567
lists them with examples. We kept all 30 buckets and clarified their scope.
For example, distinguish a literal working relationship from a metaphor
about marriage, and script cuts from opinions about a theme.

After a training run, reproduce the separate comparison with

```sh
uv run --locked python -m decode_predict.transform.topics configs/ben-affleck.yaml
```

The command verifies the split digest and quote spans. It sends only masked
quotes and same-turn context to the two models, without their previous
labels. It writes `topics-v2.1.csv` in the subject's derived directory.
Join on source_id. Haiku labels every record. Sonnet independently labels
the original 50 and 50 additional publisher records, stratified by original
topic and disjoint by record. Episodes can overlap. The candidate changes
only topics. Extraction, evidence, hedge, stance, questions and audit checks
stay frozen. Never overwrite the labels under human review.

The original sample informed these definitions. Agreement on it changed
from 39 to 41 of 50. Nine former disagreements resolved, seven new ones
appeared and two persisted. The extra publisher sample had 40 matches in
50. Haiku changed 109 of 351 topics and assigned 37 to other, up from 26.
These are training diagnostics. They do not establish better accuracy or
satisfy the human gate.
