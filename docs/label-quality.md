# C4 and C11 label quality

Use the same graded 100 TRAIN passages for every version. The gold owner
freezes the draw, checks exclusions and supplies the independent grades.
Do not substitute a tuning sample. Run the report on aligned evaluation
tables after the blind grades are locked.

```sh
python -m decode_predict.label_report configs/ben-affleck.yaml \
  data/derived/ben-affleck/gold-graded.parquet \
  data/derived/ben-affleck/labels/v1 data/derived/ben-affleck/labels/v2
```

These are example paths. Each version directory supplies the following
Parquet projections, with one assessment per frozen passage ID. Align the
target to the frozen question before export. Duplicate passage IDs fail
validation so no arbitrary claim wins by row order.

| File | Columns |
|---|---|
| Graded gold, t1.parquet, haiku.parquet, sonnet.parquet | source_id, episode_id, claim_id, topic_code, sign |
| review_queue.parquet | source_id, episode_id |

Use canonical claim IDs from claims.parquet, v3 bank codes and signs
−1, 0 or +1. The two independent files contain pre-adjudication ratings
including the queued rows. Missing ratings are null. The accepted table
contains only complete labels. No row can be both accepted and queued.
The report checks the split digest and TRAIN membership, and reads only the
listed columns. The upstream owner verifies the sample exclusions and
independence of the two raters.

Read runs/label-quality/README.md for the comparison and quality.json for
counts, input hashes and unrounded statistics. Accuracy is the fraction of
the 100 sampled passages correct, without population weighting. A different
claim cannot receive sign credit. Nominal Krippendorff alpha uses paired
values for each field and pooled category frequencies without replacement.
Sign agreement requires the same claim. The report counts different claims
separately. With no expected disagreement, alpha is undefined.

Both sign and parent-topic accuracy must reach 90/100. Accuracy on covered
passages is diagnostic only. No report run authorizes a batch, performs
adjudication, or opens the held-out gate.

## Multi-claim development passages

The one-row projection above applies only to a separately aligned
single-claim evaluation. GOLD100 instead has multiple claims within some
passages. Do not drop duplicates by source ID or force a sign on a
no-stance passage. Use the [DEV agreement report](dev-agreement.md) for
the original and adjudicated development comparisons. It preserves the
reviewed claim indices, accounts for missed and extra claims separately,
and does not open the TEST answers. Contested extraction decisions are
distinct from the size of a production review queue.
