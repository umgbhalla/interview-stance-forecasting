# C4 Haiku pilot and human audit

The original 351 TRAIN records were scaled without a pilot. Round 1 replayed
the cached Haiku outputs for 30 records and failed. Round 2 kept the draw and
changed the classification rubric. It requires a named evaluation target,
distinguishes the evaluated object from context, and rejects unsupported
judgments, fragments, punchlines and purely descriptive comparisons.

| Round | Emitted | Speaker | Quote | Topic | Target | Sign | Value |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30/30 | 30/30 | 30/30 | 23/30 | 28/30 | 24/30 | 21/30 |
| 2 | 20/30 | 20/20 | 20/20 | 17/20 | 20/20 | 19/20 | 17/20 |

The agent graded against source text. Caption speaker checks used reviewed
text ranges without listening to audio. Round 1 target was implicit in the
rewrite. The ten round 2 abstentions included five justified exclusions, four
possible misses and one clear miss. Precision conditions on emitted fields.
The sample was used to revise the prompt, so these figures are development
diagnostics. They cannot establish accuracy on new data or recall across
unextracted spans. Sonnet comparisons do not enter the gate.

## First pilot archive

Use the subject's frozen TRAIN manifest, split and local raw cache. The
retrospective frame is the original T1 in data/derived/ben-affleck or its
identical copy at data/raw/ben-affleck/pilot-frame.parquet. The subject YAML
pins its content hash and seed. Within attribution × original sign, allocate
one per cell and distribute remaining slots by largest remainder on unused
capacity. Order by SHA256(seed|source_id) within cell. Inclusion probability
is n_h/N_h. Publisher counts for negative, mixed and positive were 7/81,
2/12 and 15/201. Caption counts were 1/6, 1/1 and 4/50. For a new frame
without a historical T1 hash, sample TRAIN chunks by attribution.

The original two rounds and pilot-r2 remain archived. A new round
creates a blank sheet. Each retry requires a changed prompt hash. Use the
next unused number on this checkout. The original classifier is in d7ed5fb.
The two-round workflow is preserved at 3cfa7d9.

## Teacher examples and batch gates

Use the same cowtree with the original graded stance-2.csv and matching
data/raw/ben-affleck/pilot/stance-2.json. The YAML selects five examples
approved on all six fields. The loader checks the CSV and model output
digests and matches each quote against the frozen TRAIN turn. It inserts
masked quotes with their verified labels into the classifier at runtime.
No transcript text is embedded in the repository. The new stance-gold
draw excludes all 30 older pilot IDs. The remaining 321 records use the
same stratification with a separate pinned seed. A retry keeps the draw.

Run from the lane root with the project environment loaded. Use the next
unused round number for a changed prompt. On a clean replay of the final
prompt start at 1. Never overwrite or renumber existing rounds.

```sh
subject=configs/ben-affleck.yaml
python -m decode_predict.transform.pilot "$subject" --round 1
# Complete the source review, then verify the current round.
python -m decode_predict.transform.pilot "$subject"
# Use the actual frozen round number in this workspace.
python -m decode_predict.transform.pilot "$subject" --scale 6
```

The verifier freezes the passing prompt, draw, output and grade hashes.
Each scale invocation checks them and resumes the same chronological run.
Stance batches contain 424 chunks. Host and standalone topic jobs use
64 inputs. After each batch the command stops for source grading, including
the final batch. Open runs/pilot/spot-<step>-<round>-b<batch>.csv and the
corresponding unmodified JSON under data/raw/<subject>/pilot. The sample
is a simple random draw of ceil(emitted/20) by SHA256(seed|source_id)
using a recorded seed derived from the step, round, prompt hash and batch.
Abstentions do not enter the precision denominator. Record all reasons,
then repeat the same scale command. A failed batch stops the run. Preserve
it, change the prompt and repeat the pilot before starting a new run.
Do not edit a worker response. Count unique source IDs when reporting gold
set growth. Repeated grades measure revisions on the same material.

Keep each runs/pilot/<step>-<round>.csv and JSON receipt in the same
workspace. Raw results stay in data/raw/<subject>/pilot. Use source_id to
look up the original turn and offsets. Give each field yes or no and a
specific reason. For a rejected record use absent and explain the rejection.
Verification locks the graded sheet digest. Require at least 20 emitted
pilot rows, 90% speaker, verbatim quote and sign precision and 80% topic precision.
Report target and value separately. The gate checks the latest round only.

Host turns come from deterministic speaker alignment. To pilot Haiku labels
run the relevant command with a round number. Omit the number to verify the
latest grades before bulk work. Each step draws 30 by attribution. Check
speaker and exact host text against the transcript for both host steps.
Grade topic and target for host-question and each requested category for
question-tags. Each question tag requires 90% agreement with source grades.
The legacy five-field run failed fresh checks. Use the v3 reference for TRAIN.
See [the pilot results](../report/question-tag-pilot.md).
No stance is requested from a host tagger.

```sh
python -m decode_predict.questions "$subject" 1
python -m decode_predict.host_features "$subject" 1
python -m decode_predict.transform.topics "$subject" 1
```

## Original receipts and scope

| Round | Prompt SHA256 | Graded CSV SHA256 |
|---|---|---|
| 1 | 3028f0c4a4542558da1af54386c3f1b70ba46c45317c10dcfb58b0fa81b9e203 | 3fb0a60f81bc3b934e056d86d7e5209a02ca2a97feecebfea51505c00895a8de |
| 2 | f12f2ceac1d1d5c974bbd73931b8ebdee45892a4c4c359a38ec39da1577602cd | 05106c7f84a05c244a0382e46151fa9fabf4a6e53acf5b357b420e3683105f31 |

Round 2 produced 254 records from 848 TRAIN chunks. The primary publisher
track has 213 and the combined track adds 41 captions. Haiku classified all
254, including one fallback span from Sonnet. The separate pilot-r2 directory
contains T1–T4 and audit-design.json with all selection probabilities.
Umang's data/raw/ben-affleck/audit-stance-r2.csv has 50 records drawn across
44 episode × revised sign cells. Record human_sign and human_value before
joining machine labels. This is an extraction audit across accepted T1,
separate from the screened host-question prediction population. The original
audit and train-host-v1 remain intact. Do not promote the revision or score
held-out data before human approval.

## Few-shot development history

Fractions use emitted rows as the denominator. The agent reviewed rejected
rows separately. Speaker and quote passed on every emitted pilot row.
The same 30 inputs were used throughout. A good development score does
not establish generalization.

| Round | Emitted | Topic | Target | Sign | Value | Decision |
|---|---:|---:|---:|---:|---:|---|
| 1 | 17 | 10 | 15 | 14 | 10 | Stop |
| 2 | 18 | 14 | 17 | 15 | 15 | Stop |
| 3 | 21 | 19 | 19 | 19 | 17 | Start batches |
| 4 | 18 | 17 | 17 | 16 | 13 | Stop |
| 5 | 19 | 16 | 18 | 17 | 15 | Stop |
| 6 | 21 | 20 | 20 | 19 | 17 | Restart batches |

Round 3 first batch passed on 7 of 128 emitted rows. The second failed
on 7 of 130 with 4 correct topics and 5 correct signs. A mixed experience
and reported speech were treated as praise. This stopped publication.
Round 6 asks the worker to state the basis for the direction and attribution
before assigning a label. The grader checks the source independently.

The passing round 6 hash is
`7930b71b0f3b37d44a306b5acdc4505f8b20a032a1d99a2661f9df0f39536200`.
Batch 1 emitted 146, with eight checks, seven correct topics and values
and all other fields correct. Batch 2 emitted 153, with all fields correct
on eight checks. Five of these sixteen checks repeated previously reviewed
IDs. The gold archive has 84 unique IDs, including abstentions. It is a
development resource. These small checks include repeated sources and
must not be treated as independent validation or an estimate of recall.

The revised TRAIN tables are in data/derived/ben-affleck/pilot-gold-r6.
The primary publisher subset has 250 records and the combined set has
299. Umang's separate data/raw/ben-affleck/audit-stance-gold-r6.csv
hides model signs. The 53 episode by three-way sign cells exceed the
50-row budget. Only this new extraction audit uses the 47 nonempty
episode by negative versus nonnegative strata. The original signs,
probabilities and seed remain in pilot-gold-r6/audit-design.json.
Keep all earlier audits and screened host tables unchanged.

## Question cue teacher and batch checks

The TRAIN five-tag worker is retired. The reference fields remain in use.
For a separately authorized cue pilot, `transform.host_teacher.review_cues`
prepares a Haiku prompt from four fully approved round-4 examples.
Supply the original screened mapping of question IDs to masked host text
and the corresponding attribution mapping. Only framing and controversy
enter the prompt. The prompt hash covers the rendered examples, rubric,
schema and inference code. No answer text enters this path.

Pilot and spot CSVs in runs/pilot are teacher records. Keep them with
their draw JSON, per-round grades and freeze receipt. Preserve raw model
responses under data/raw. Check the historical digests in
[the receipt manifest](../report/question-tag-receipts.json). The seven
sheets cover 60 distinct questions. Counting the six tuning rounds as
180 different questions would inflate the gold count. Keep teacher records
separate from the independent blind evaluation sample.

A new cue pilot excludes all prior pilot and spot IDs and matching texts.
Grade each field and record reasons on the seeded 30-question draw.
Recheck with the same round number to lock the grades. Each cue must
reach 90%. A changed prompt requires another round on the same draw.
Only a passing freeze permits the scaling path with number=None.
The worker processes the remaining questions in batches of at most 64.
Each batch draws 5% rounded up by seeded hash and records the inclusion
probability. The previous 30-question legacy check stays intact.
A missing or failed spot grade stops the next batch. Change the rubric,
prompt or schema and re-pilot after failure. Never modify a worker response.
