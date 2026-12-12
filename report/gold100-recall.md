# GOLD100 · R6 TRAIN extraction audit

**Hold the stage-2 headline.** R6 recovered six of 58 gold stances
(10.3%). All six had the right sign, topic parent and exact leaf.
These six matches are too few to establish 90% precision. The shortfall
is primarily extraction. Even among negative judgments fully present in a
single processed chunk, just one of 18 was recovered.

## Sign confusion matrix

| Blind reference | Predicted negative | Zero | Positive | Missing | Recall |
|---|---:|---:|---:|---:|---:|
| Negative | 2 | 0 | 0 | 28 | 2/30 (6.7%) |
| Zero | 0 | 0 | 0 | 2 | 0/2 (0%) |
| Positive | 0 | 0 | 4 | 22 | 4/26 (15.4%) |
| No matching gold stance | 0 | 0 | 0 | — | — |

Negative precision was 2/2 and positive precision was 4/4. Zero precision
is undefined because there were no zero predictions. None of the 62
passages without a gold stance produced a false positive. R6 emitted at
least one label for 6/100 passages and 6/38 stance-bearing passages
(15.8%). All six matches were on the question target. Recall there was
6/47 (12.8%), including 2/26 negative, 0/1 zero and 4/20 positive. The
other 11 stances were off target and none was retrieved.

## Evidence coverage

| Evidence scope | Stances | Matches | Misses |
|---|---:|---:|---:|
| Entire span in one processed chunk | 35 | 5 | 30 |
| In the turn but split or partially exposed | 5 | 1 | 4 |
| Turn shorter than 40 characters, no chunk | 5 | 0 | 5 |
| Span absent from the frozen turn | 13 | 0 | 13 |

Both R6 batch receipts account for all 118 chunks from 72 turns.
The other 28 turns generated no chunk. Thirteen reference spans across
six turns are absent from the frozen answer text even after collapsing
whitespace. The source review in #4974 located four before and nine after the frozen answer. Counting only
the 45 spans present in the turn gives 6/45 overall (13.3%), 2/24 negative
(8.3%), 0/2 zero and 4/19 positive (21.1%). This restriction does not
reverse the decision. Inspect the missing fully exposed judgments and
the short-turn filter before fitting a model on these labels.

## Interpretation and reproducibility

This is a blind proxy sample of 100 passages from 115 eligible turns after
prior audit and pilot exclusions, stratified by episode and attribution.
Counts are unweighted and conditional on this sample. They do not establish
a population-wide sign bias. The six matches come from two episodes. The
fresh human audit remains separate.

Use all 295 post-exclusion R6 records (72 negative, 8 zero, 215 positive)
to measure extraction. Filtering to successful modelling inputs before
measuring recall would drop missing cases. Compare by episode and turn,
then check the quote at its exact offsets and require evidence overlap
and a reviewed target match. Three matches have nonzero chunk offsets.
One additional R6 record shares a question with a sampled turn but comes
from another turn. It is outside the sample. Each gold stance is counted
once. No-stance passages are not neutral stances.

```sh
python -m decode_predict.gold_recall "$DP_DATA_LANE/data" \
  "$PRIMARY/data/derived/ben-affleck/gold100-graded.csv"
```

The first argument points to the dp-data checkout containing the frozen
passages, R6 source spans, labels and batch receipts. The second is the
blind reference CSV. The script pins every input and writes metrics.json
and an ID-only matching ledger with signs and decision flags under
runs/gold-recall. No transcript text is exported. A revised reference needs
a new match review. See [the metrics and input hashes](gold100-metrics.json).
