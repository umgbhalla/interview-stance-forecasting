# Ben Affleck host-question codebooks

Use these tables with the [public release](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances).
All four files are UTF-8 CSVs with headers. Preserve codes as strings.
Each host question has one topic and three framing fields. Join the host
and framing tables by `question_id` before joining to any stance records.
Multiple answers to a question share the same question codes.

## Topic and framing

[topics.csv](topics.csv) defines the 83 codes in topic bank v3. The 44 roots
include 11 with children. A root points to itself in `parent_code`.
A terminal code has `is_leaf=1`, including roots without children.
The file retains the bank's IDs, labels and boundaries and omits transcript
examples. Policy groups draw on the Comparative Agendas Project. Other
groups use ANES, GSS, IPTC, Academy craft categories and O*NET concepts.

1. Identify the object of the host's question. Use up to two preceding host
   turns only to resolve references. Do not use any answer, predicted sign
   or outside biographical knowledge.
2. Use the most specific applicable code. If no child fits, use its parent.
   The families are policy (P), politics and institutions (A), entertainment
   and work (E), and society and interests (S). X marks excluded personal
   matters. N01 covers interview management and N02 unresolved references.
   Keep X and N distinct in annotation. Exclude both from repeat matching.
3. Join `host-topics-train.csv.topic_code` to `topics.csv.topic_code` for
   an exact lookup. For a parent lookup, join the host's `parent_code` to
   the dictionary's unique `topic_code`. Joining two parent columns can
   multiply records. Answer-side topics are separate outcomes.

[framing.csv](framing.csv) defines each allowed `(field, value)` pair for
`framing-train.csv`. Code the direction the wording encourages (`invites`),
the host's attitude toward the interviewee (`tone`) and the main request
(`qtype`) independently. A friendly interviewer can invite criticism.
An open question can elicit a negative stance. Never infer a code from the
reply or convert missing data to neutral.

## Agreement before resolution

[kappas.csv](kappas.csv) compares independent Opus and Sonnet labels on all
347 TRAIN question IDs across seven batches, one count per question,
including excluded and unresolved topics. Exact-code agreement includes
parent fallbacks. The resolver reviewed 115 exact-topic disagreements and
84 questions with at least one framing disagreement. These coefficients
measure reproducibility between coders. They do not measure human accuracy.

| Field | Matches / 347 | Cohen's κ |
|---|---:|---:|
| Parent | 277 | 0.775 |
| Exact topic | 232 | 0.656 |
| Invitation | 308 | 0.755 |
| Tone | 321 | 0.808 |
| Request type | 305 | 0.821 |

For each field, `chance_numerator` is the sum over categories of the
product of the two coders' marginal counts. With n questions, m matches
and c as that sum, pooled unweighted κ is `(n*m - c)/(n*n - c)`.
The published totals support this calculation without private coder files.
See [topic agreement](../host-topic-agreement.md) and [TRAIN framing](../../reports/train/framing/README.md).

## Stance Point crosswalk

[stancepoint.csv](stancepoint.csv) indexes all 25 distinct `question_url`
identifiers in [Stance Point, 2026 Q2](https://doi.org/10.5281/zenodo.24954923)
([Hub](https://huggingface.co/datasets/stancepoint/stancepoint-positions),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The mapping
and short descriptions are our additions. No speaker observations are
redistributed. Source CSV SHA256
`b8a430fa1fbbd25c3b5c3c8de20bfcc660bd2e492d1d8dc03c9c9afbc8fb0ef4`.

| Relation | Count | Interpretation |
|---|---:|---|
| broad | 8 | The proposition addresses the indicated domain. |
| adjacent | 16 | A nearby subject, often a technical forecast outside the policy code's scope. Review before use. |
| unmapped | 1 | The proposition spans multiple domains. Its code is empty. |

Start from distinct external question URLs and join to this file by
`question_url`. Look up nonempty codes in `topics.csv`. In the reverse
direction a topic can suggest many propositions. Start with `broad` only.
Keep unmatched topics unmatched. P17 covers technology policy, while E03.3
specifically covers film production technology. A general AI prompt does
not establish a film-production link. No mapping here establishes the same
target, proposition, polarity, retest pair or a shared training label.

Only P19.1926 (international organisations) occurs both in the broad
mapping and as an exact code in the 347 TRAIN host rows. Even there,
an organisation's role in one policy area says nothing about its role in
another. This crosswalk is a manual guide for finding related material.
The κ values above apply only to the host coding.

## Repeat support on TRAIN

The independent eligibility check used the benchmark TRAIN membership
(SHA256 `5f8e035377d9e7c6e8bb9f00fd8dd94474079641729f9ed9f48b3470714e0210`).
Of 347 IDs, 336 had fold ≥ 0, including warmup. Removing 26 X/N codes and
21 assignments to parents with children left 289 questions. The query
below counts unordered pairs once, regardless of stance multiplicity.
Import the TRAIN files as `train_folds`, `host_topics`, `framing` and
`labels`, and the dictionary as `topics`. Dates are ISO strings.

```sql
WITH metadata AS (
  SELECT DISTINCT question_id, appearance_id, date FROM labels
), eligible AS (
  SELECT question_id, appearance_id, substr(date, 1, 4) AS yr, topic_code, invites
  FROM train_folds
  JOIN metadata USING (question_id)
  JOIN host_topics USING (question_id)
  JOIN framing USING (question_id)
  JOIN topics USING (topic_code, parent_code)
  WHERE fold >= 0 AND is_leaf = 1 AND substr(topic_code, 1, 1) NOT IN ('X', 'N')
)
SELECT a.invites, count(*) AS pairs
FROM eligible a JOIN eligible b USING (topic_code, invites)
WHERE a.question_id < b.question_id AND a.yr <> b.yr
  AND a.appearance_id <> b.appearance_id
GROUP BY a.invites
```

The 959 pairs (13 negative, 895 neutral, 51 positive invitations)
involve 217 questions and 36 appearances. Neutral invitations on project
choice and career direction (E04.1) account for 411 pairs. One question
appears in 30 pairs. Treat these as candidates for review. They are
dependent observations and cannot establish a retest ceiling on their own.
