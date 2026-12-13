# Interview Stance Forecasting

[Interview Stance Forecasting](https://github.com/umgbhalla/interview-stance-forecasting) estimates how likely Ben Affleck is to express a negative stance from the host’s question topic and the interview occasion.

[Ben Affleck Interview Stances](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances) is the public CC BY 4.0 dataset. See the [dataset card](docs/model-card.md) for table definitions and the [release manifest](reports/public-benchmark/README.md) for verification.

Run the public-text pilot through training extraction, audit preparation and train-only cross-validation. The held-out evaluation stays closed.

The [public topic bank](research/topic_bank.csv) uses short paraphrases with training IDs. See the [redaction record](docs/redaction.md). All 83 topic IDs and parent mappings are unchanged.
Historical registrations and exact replay scripts such as P7 require the original private codebook bytes.
The published model states and evaluation receipts retain their original hashes.
Use Python 3.13 and uv on Hyperion. Load credentials in the shell only.

```sh
set -a
. ~/projects/decode-predict/decode-predict/.env
set +a
uv sync --locked --all-extras
export TABPFN_DISABLE_TELEMETRY=1
uv run --locked --all-extras dp run --subject configs/ben-affleck.yaml
uv run --locked dp fixtures --seed 0
uv run --locked --all-extras pytest -q
```

Add `--publish` to the run to upload only the manifest, split and derived tables to the configured private HF dataset. Synthetic fixtures live in `data/fixtures`. Raw text, legacy API responses and the audit stay in `data/raw/<subject>`. Keep that directory on Hyperion. New extraction and tag receipts use `runs/llm_cache/transforms`. Set `DP_LLM_CACHE` to the shared cache directory to reuse them across worktrees. A cold run requires the public sources, model downloads and paid API calls. Publishers can change captions or remove pages. The pinned digest rejects changed episodes.

## Inputs and freeze

For another subject, create a YAML with a subject slug, name, aliases, mask_names (space-separated tokens), dataset and sources. Use a unique id, url and paragraph selector for labelled HTML with an air date or publication time. For English YouTube captions use the video id and a reviewed half-open line range after removing VTT tags, timing and rolling duplicates. Check the speaker and avoid duplicate appearances. Ingest uses yt-dlp with media download disabled.

Start without split_sha256 or split_receipt. Inspect manifest.csv and splits.json under `data/derived/<subject>`. Freeze near 80% by count with whole dates kept together. Post the printed SHA-256 before extraction. Set split_sha256 and split_receipt to that digest and post number. The hash binds episode membership and extracted turns. Source dates are checked in the manifest. Configure 30 fixed topics plus the implicit other bucket.

The v2 training extension keeps all original episode hashes and the same ten held-out IDs. The cutoff stays at 2025-04-17. The new split has 47 train episodes, including 15 with publisher labels and 32 caption excerpts. It adds three Charlie Rose segments, two Interview Magazine interviews and one Fresh Air interview. The Charlie Rose guest ID and time interval exclude the Gone Girl trailer and closing clip. Fresh Air film dialogue marked as a role is skipped. Use the matching manifest and split from the same dataset revision in a fresh directory. The frozen ingest path reads only training transcripts.

The v2 topics come from 115 prior training quotes and 148 new train turns longer than 80 characters, truncated to 350 characters. We centered and normalized BGE embeddings, ran 30 spherical k-means clusters for 20 rounds with seed 0, then named and consolidated themes from the nearest examples. For example, we separated actor performance, director skill and overall film quality. To reproduce the examples locally use `uv run --locked python -m decode_predict.transform.cluster PRIOR_DIR > data/raw/clusters.txt` with the prior split and T1 from private HF revision `6b98a3520e94ee20e5bd2be9b9d89f3306afc642` in PRIOR_DIR.

Air, publication and upload dates are proxies for the original conversation. Published turns come from explicit labels. Caption boundaries were selected from text without audio verification. Many are partial and have transcription errors. A null attribution score marks excerpts. A score of one marks an explicit label, with no independent verification. The corpus includes speeches and short clips. It is uneven across years and formats.

## Training outputs and audit

The model receives masked answer chunks only, without the host question. Chunks use sentence breaks where possible, with a 260-character maximum. Fragments shorter than 40 characters are skipped. The name list is heuristic and contextual clues remain. Haiku returns at most one opinion per chunk with two axis assessments and one neutral question. Haiku screens all candidates for a supported opinion using the masked quote and answer alone. It sees neither proposed labels nor audit decisions. Haiku assigns final topic and stance to each supported quote with up to 250 characters on each side from that turn. The first pass supplies the question, hedge and axes. The audit takes a deterministic round-robin topic sample of 50 Haiku extractions. Sonnet independently labels the same masked quote and context without seeing the Haiku labels. This measures classification given selected evidence. Sonnet also independently extracts from the original chunk. Missing extractions count as disagreements. Sonnet fallback spans stay outside the model comparison. Source IDs encode episode, turn and chunk offset. Quote offsets count Unicode characters in the original turn, end exclusive.

- T1 stores exact cited opinions on a scale from −2 strongly against to +2 strongly for. Ordinary approval and criticism score +1 and −1. Extreme judgments such as “best ever” and “terrible” score +2 and −2. Zero requires pros and cons of the same target. Hedge is independent.
- T2 summarizes each topic at training end. Slope and recency use days. Fit supervised models on prior-only histories.
- T3 contains two placements per record. Negative means progressive on policy or industry insider. Positive means conservative or outsider. Zero also encodes insufficient evidence. The topic map chooses the larger total absolute signal and omits ties. Axis polarity may differ from proposition agreement.
- T4 links canonical questions to earlier training dates by cosine of normalized BGE-small-en-v1.5 CLS embeddings. First-date links are null.

Review `data/raw/<subject>/audit.csv` against the source links and context. Mark speaker_ok, quote_ok, topic_ok and stance_ok for each row. The sonnet_topic and sonnet_stance columns refer to the fixed quote. The reextracted columns show the independent Sonnet extraction, or blanks when unusable. Record disagreements in notes. The sample emphasizes topic coverage and does not estimate corpus-wide accuracy. Preserve it across reruns. Umang and remote.claude must check 50 rows and Umang must approve at least 45 correct before proceeding. No held-out extraction, linking or scoring runs here.

## Prediction boundary

LLMs may transform source evidence. Only tabular, content, dynamic and
hybrid models predict stances. Scoring uses deterministic code. Previously
cached answer guesses and leak probes stay outside both stages.

## Primary host evaluation

Run `uv run --locked --extra tabular python scripts/host-primary.py`
on the screened training files. The [protocol](docs/host-eval.md) describes
the nested episode splits, sign target, probability scores and model freeze.
Hybrid-tree and LLM references are excluded from selection.

## Host-question report

Use [the screened training questions](docs/host-eval.md) to build
`runs/host-report/README.md`. Run `dp host-features --subject configs/ben-affleck.yaml`
to transform the reviewed masked host text, then `dp host-report --subject configs/ben-affleck.yaml`
for the offline comparison. Read negative probability and sign scores first.
The five-class scores are secondary. Historical LLM results appear only as references.
This workflow does not consume T4 rewrites or the interviewee's answer text.

## Historical five-class report

Open `runs/<subject>/report/README.md` for negativity log loss, Brier skill and secondary five-class scores.
The primary track includes only publisher-labelled episodes. The inclusive track adds captions.
Each track splits its own dates and filters all model inputs to its own episodes before fitting.
Track differences can reflect dates and target mix as well as attribution quality.
The topic taxonomy stays fixed for both tracks.

Deltas subtract the drift baseline fitted on the corresponding fold prefix.
Negativity and five-class intervals resample whole episodes. Both use 1,000 paired draws with seed 0.
Each paired draw uses identical row indices for the twin and its drift reference.
Abstentions stay blank in predictions and count as incorrect. Zero denotes balanced stance.
Each track includes `topics.csv` with per-topic accuracy and `abstentions.csv` with one reason per missing prediction.
The directory also includes the full scorecard by coverage and topic, plus per-record predictions.
A run needs the two model extras, a C++ compiler and CMake. The first run fetches the TabPFN checkpoint.
See [tabular setup](docs/tabular.md) and [historical LLM references only](docs/llm_twin.md).

Four blocks of distinct train dates define three expanding validation windows.
Each prior prefix supplies the tabular histories, [C8 drift baseline](docs/drift.md), T4 question index, content threshold and extracted T1 stance histories.
Drift uses episode dates and optional host-side domain and format tags. A target is one extracted opinion.
The fixed topic vocabulary and machine labels limit interpretation. Human review is still pending.
The report stays local and is excluded from dataset uploads.

## Synthetic M6 report

Run `uv run --locked --extra tabular dp report` from the repository root. This command reads
only the synthetic fixtures. It writes [the stage report](report/README.md),
charts, links, predictions and scorecard files under `report/`. Use
`--output runs/demo` for a separate copy. BGE downloads on first use.
For all standard tests, include the dynamic dependencies with
`uv run --locked --all-extras pytest -q`.

After the audit gate, the integration contract for any subject is as follows.

- Join chronological training T4 rows to T1 stance one-to-one on source_id.
  Call `decode_predict.content.ContentTwin().fit(records)` and retain the
  instance. At least two training dates are required. The caller must enforce
  frozen train membership. A split column, when present, must contain only train.
- Pass only question inputs to `twin.predict(questions)`. Supply canonical
  text in question or a topic for the fixture template. Use `twin.link(questions)`
  for the nearest training source, cosine and gated stance in input order.
- Pass aligned ordered outputs from any set of twins to
  `decode_predict.score.scoreboard(questions, {twin.name: predictions})`.
  Include question_id, topic, gold_stance and a boolean covered column.

## Related work

| Project | How it differs |
|---|---|
| [Stance Point](https://huggingface.co/datasets/stancepoint/stancepoint-positions) | It maps dated statements by 25 named people to propositions retrospectively. We found no forecast evaluation in the release. |
| [Supreme Court Database](https://scdb.la.psu.edu/data/2025-release-01/), [Katz et al. (2017)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0174698) and the [Supreme Court Forecasting Project](https://wusct.wustl.edu/forecast.php.html) | These studies forecast individual justices' votes from case features and past decisions. |
| [Mimir](https://huggingface.co/mdonigian/mimir-vote-predictor) and [scotus-vocal-data](https://huggingface.co/datasets/mdonigian/scotus-vocal-data) | Mimir uses acoustic features of justices' own speech during oral argument to predict their votes. |
| [WWTD-2025](https://huggingface.co/datasets/LightningRodLabs/WWTD-2025) and [Trump-Forecaster](https://huggingface.co/LightningRodLabs/Trump-Forecaster) | The target is whether a specified event involving Trump or his administration occurs by a deadline. |
| [InterviewSim](https://arxiv.org/abs/2602.20294) | It evaluates simulated replies on later interviews. Its [public examples](https://github.com/SalesforceAIResearch/InterviewSim/blob/main/docs/RELEASE_BOUNDARY.md) are fictional, and the real interviews remain private. |
| [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) | It tests predictions of later survey responses from participants whose identities are withheld. |

We found no public release combining one named interviewee's dated signed stances, host-only question coding and a frozen non-LLM model evaluated on later interviews; this is a bounded search, not a priority claim.
