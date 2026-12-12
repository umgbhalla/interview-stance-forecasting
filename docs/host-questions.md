# Training questions and sign audit

## C4 masked-question review

The original #4681 host_inputs.parquet (SHA256 prefix 9c41bb45) is
**provisional, failed target review**. Retain it for the #4756 frozen
comparison. The reviewed replacement in the data cowtree is
`data/raw/ben-affleck/host-question-r3/host_inputs.parquet`, SHA256
`2d585775647f1003a01d06a7f7e2a9610cd67a25a2fc07eacd7b3954515126ec`.
The masked text and IDs match the original. There are 32 changed topics
and 86 changed target strings. The original 195 labels are unchanged.
Use this version explicitly for new v2 transformations. It has no v3
context resolution and retains 32 unspecified targets and 46 other topics.

| Round | Correct targets | Correct topics | Grade CSV on the board |
|---|---:|---:|---|
| Original Haiku replay | 23/30 | 26/30 | #4840 |
| Five examples | 22/30 | 22/30 | #4843 |
| Evidence words before labels | 27/30 | 26/30 | #4844 |

The target gate is 90% and the topic gate is 80%. Check the specific
object and action from the masked host words only. Reject invented
qualifiers, missing material restrictions and targets over eight words.
Use unspecified for unresolved references. The five reviewed examples
were outside the fixed 27/108 publisher and 3/11 caption draw.
The frozen round 3 prompt passed both batch checks (4/64 and 3/55).
Five of seven checked questions were also in the pilot. These are
development checks and provide limited evidence about unseen questions.

## Replay

The split from post 4530 stays fixed. No episodes or answers moved. The
alignment freeze in post 4679 binds the split digest and the question,
answer, source and offsets of each of 559 training turns. Rebuild after
the original training run with the same local sources, cached labels,
runs/pilot/host-examples.csv, local pilot/host-examples.json, and the
graded host-question and spot-host-question receipts under runs/pilot.
The archived pilot CSVs are in board thread #4839. For a new round append
its number to the command, grade the created sheet and verify before
scaling. Preserve earlier rounds. The command without a round resumes
the latest passing prompt and stops for each pending spot check.

```sh
uv run --locked python -m decode_predict.questions configs/ben-affleck.yaml
```

The runner verifies the split, original answer hashes, alignment hash and
verbatim quote spans before labeling. It reads only training sources.
It can use paid Anthropic calls on a cold cache. Haiku extracts a topic and
a neutral target phrase once per distinct masked question ID. It receives
no answer, T1 topic, stance, answer rewrite or prediction request.
The topic vocabulary itself was developed on the training corpus.

## Files

Keep the following in `data/raw/ben-affleck/` on Hyperion. Revised
host_inputs and host_records live under host-question-rN/ so the
original inputs stay frozen.

- `host_turns.parquet` keeps the preceding host text, raw answer, source
  indices and pairing status for every frozen answer turn.
- `host_records.parquet` holds one row per matched opinion. It includes
  the original host question, frozen answer, topic, target, episode ID,
  stance, sign and quote offsets. This is a review table.
- `host_inputs.parquet` contains one row per question for feature building.
  Use masked_question, topic and target. Keep identifiers, dates and
  attribution methods for joining, ordering and grouping.
- `audit.csv` is the existing 50-row hand check from post 4552. Preserve
  it. Review speaker, quotation, topic and stance. Note sign errors and
  intensity-only errors separately. Umang must approve at least 45/50.

The following derived tables live in `data/derived/ben-affleck/`.

- `host_labels.parquet` links question_id to source_id and the original
  stance and sign. Join after prediction. Multiple records may share one
  question. Keep episodes together in validation and bootstrap samples.
- `host_episodes.csv` reports record counts, negative counts, shares and
  unique question counts for each of the 47 training episodes, including
  episodes without accepted opinions.
- `host_coverage.csv` accounts for all 351 original opinions by source_id.
- `host_summary.json` gives five-year windows, episode concentration and
  paired model agreement. Matrix rows are Haiku, columns Sonnet. The order
  is negative, neutral, positive. No automated statistic opens the gate.

## Pairing limits

Publisher units are nonempty text lines, transcript paragraphs or Charlie
Rose speaker turns. We check the speaker against a per-source list.
Interviewer prompts include audience callers. A direct question requires
an adjacent host turn with a question mark. The reviewed map identifies
specific earlier prompts for continuations and indirect questions.
Statements, clip boundaries and unresolved speakers stay out of prediction.
Caption ranges are zero-based and half-open, with character offsets into
space-joined caption lines. They trim mixed-speaker lines before the frozen
answer excerpt. They were reviewed in text only. ASR errors and short,
ambiguous questions remain. A frozen excerpt can start partway into a reply.

The 195 linked records represent 119 questions. Seventeen questions have
multiple observed signs. A quotation later in an answer can address another
subject. These links require human review before treating the quotation as
a label for the host's target. The output deliberately preserves conflicting
evidence. It does not select a favorable sign or count the records as
independent interviews. Historical T4 questions were rewritten from answers.
Keep them out of the new question-only feature pipeline.

## Training distribution

Of 351 records, 87 are negative. The median among 36 nonempty episodes is
two records. Episode p2 contributes 85/351 (24.2%) overall and 64/195
(32.8%) of the paired set. The paired set spans 22 episodes. Its 180
publisher records come from 11 episodes. The 15 caption records come from
another 11. The 156 exclusions comprise 86 statements or fragments, 32
without an adjacent host and 38 caption records without a recoverable
question. The period estimates are record-weighted and sensitive to the
mix of sources and topics.

| Period | All negative / total | With a host question |
|---|---:|---:|
| 2000–04 | 45/163 (27.6%) | 23/88 (26.1%) |
| 2005–09 | 4/28 (14.3%) | 3/22 (13.6%) |
| 2010–14 | 30/85 (35.3%) | 22/51 (43.1%) |
| 2015–19 | 7/55 (12.7%) | 3/22 (13.6%) |
| 2020–24 | 1/20 (5.0%) | 0/12 (0.0%) |

On the unchanged 4552 sample, the models agreed on the same quote's exact
stance 42/50 times and sign 48/50 times. Both sign differences involved
neutral versus positive. For independent re-extraction, 47/50 were usable
and 45/50 agreed on sign. The sample is topic-stratified. It cannot
establish accuracy, recall or the correctness of host pairing.
