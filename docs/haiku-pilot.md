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

## Reproduce the loop

Use the subject's frozen TRAIN manifest, split and local raw cache. The
retrospective frame is the original T1 in data/derived/ben-affleck or its
identical copy at data/raw/ben-affleck/pilot-frame.parquet. The subject YAML
pins its content hash and seed. Within attribution × original sign, allocate
one per cell and distribute remaining slots by largest remainder on unused
capacity. Order by SHA256(seed|source_id) within cell. Inclusion probability
is n_h/N_h. Publisher counts for negative, mixed and positive were 7/81,
2/12 and 15/201. Caption counts were 1/6, 1/1 and 4/50. For a new frame
without a historical T1 hash, sample TRAIN chunks by attribution.

Run from the lane root with the project environment loaded. A new round
creates a blank sheet. Each retry requires a changed prompt hash. Use the
next unused number on this checkout. The original classifier is in d7ed5fb.

```sh
subject=configs/ben-affleck.yaml
python -m decode_predict.transform.pilot "$subject" --round 1
# Grade the sheet against the source before verifying.
python -m decode_predict.transform.pilot "$subject"
# After revising a failed prompt, repeat the review on the same IDs.
python -m decode_predict.transform.pilot "$subject" --round 2
python -m decode_predict.transform.pilot "$subject"
python -m decode_predict.transform.pilot "$subject" --scale 2
```

Keep each runs/pilot/<step>-<round>.csv and JSON receipt in the same
workspace. Raw results stay in data/raw/<subject>/pilot. Use source_id to
look up the original turn and offsets. Give each field yes or no and a
specific reason. For a rejected record use absent and explain the rejection.
Verification locks the graded sheet digest. Require at least 20 emitted
rows, 90% speaker, verbatim quote and sign precision and 80% topic precision.
Report target and value separately. The gate checks the latest round only.

Host turns come from deterministic speaker alignment. To pilot Haiku labels
run the relevant command with a round number. Omit the number to verify the
latest grades before bulk work. Each step draws 30 by attribution. Check
speaker and exact host text against the transcript for both host steps.
Grade topic and target for host-question and each requested category for
question-tags. The latter uses the same 80% threshold per categorical tag.
No stance is requested from a host tagger.

```sh
python -m decode_predict.questions "$subject" 1
python -m decode_predict.host_features "$subject" 1
python -m decode_predict.transform.topics "$subject" 1
```

## Receipts and scope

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
