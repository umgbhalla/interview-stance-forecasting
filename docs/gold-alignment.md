# GOLD100 claim alignment

Use `decode_predict.gold_alignment` for a reviewed long-format slice.
Keep the original sheets private and unchanged. The caller must select
only the approved passage IDs before loading ratings. Do not mix DEV
and TEST. No model or provider participates in evaluation.

## Align evidence first

Review each claim against evidence in its passage. Resolve target,
dimension, scale and polarity independently of the predicted topic or
sign. Record one reviewed tuple per matched gold stance, keyed by
source_id, episode_id and stance_n. Omit unresolved matches from the
crosswalk. An answer with no stance keeps a null stance_n and sign.
A zero sign is a recorded judgment. The 50 reference-only pilot rows
do not supply the crosswalk.

Pass a Series of approved episode IDs indexed by source_id and a mapping
from topic codes to parents. Parent codes map to themselves.

```python
from decode_predict.gold_alignment import compare, project_gold

gold = project_gold(grades, crosswalk, passages, parents)
ledger, metrics = compare(
    gold, accepted, review_queue, parents=parents, raters=(left, right)
)
```

`project_gold` computes the shared canonical hash with
`decode_predict.claims.claim_id`, checks supplied hashes, and rejects
duplicate links within a passage. It preserves every gold row and the
on_question_target flag. The leaf becomes topic_code. No text is exported.

## Count each decision once

Use source_id, episode_id and claim_id for the review queue. Add topic_code
and sign for accepted claims and independent pre-adjudication ratings.
A queued claim cannot also be accepted. Other claims from the same passage
may be accepted. Unresolved, missed and queued stances remain in the
recovery denominator. No-stance passages remain in the ledger and count
toward passage totals. Unmatched predictions are counted separately.

Supply both independent rating tables only when available. Nominal alpha
uses paired claims before adjudication, including those subsequently
queued. Report paired counts and one-versus-rest alpha per sign. Alpha
is undefined without paired variation. Do not infer production agreement
from development overlap.
