---
pretty_name: "Ben Affleck Interview Stances"
task_categories: [tabular-classification]
size_categories: [n<1K]
license: cc-by-4.0
configs:
- config_name: labels-train
  default: true
  data_files:
  - split: train
    path: labels-train.csv
- config_name: labels-sealed
  data_files:
  - split: test
    path: labels-sealed.csv
- config_name: host-topics-train
  data_files:
  - split: train
    path: host-topics-train.csv
- config_name: host-topics-sealed
  data_files:
  - split: test
    path: host-topics-sealed.csv
- config_name: framing-train
  data_files:
  - split: train
    path: framing-train.csv
- config_name: framing-sealed
  data_files:
  - split: test
    path: framing-sealed.csv
- config_name: occasion-train
  data_files:
  - split: train
    path: occasion-train.csv
- config_name: occasion-sealed
  data_files:
  - split: test
    path: occasion-sealed.csv
- config_name: stance-proposals
  data_files:
  - split: train
    path: stance-proposals.csv
- config_name: coverage
  data_files:
  - split: metadata
    path: coverage.csv
- config_name: registry-public
  data_files:
  - split: metadata
    path: registry-public.csv
language:
- en
tags:
- tabular
- research
- stance-detection
---

# Ben Affleck Interview Stances

Version 2 includes TRAIN and completed evaluation labels for Ben Affleck's public answers, host-side annotations and two frozen model states. P3 estimates the probability that an eligible, on-target stance will be negative given the host's topic and the occasion. It conditions on a stance being present. It cannot tell whether the person will answer, what words they will use or what they privately believe.

Use the release to study annotation reliability and topic coverage. Avoid personal assessments, individual decisions or treating inferred labels as quotations. The study does not establish performance for other speakers.

## Files and scope

Use the dataset viewer's configuration menu to select a table. The files named `sealed` describe the two completed evaluation windows. Their labels are now public. Treat them as historical evaluation data and reserve future interviews for independent confirmation. The release omits transcripts, evidence spans, claims, free-text targets and individual predictions.

| Files | Contents |
|---|---|
| `labels-train.csv` | 670 eligible stances from 347 questions, 361 turns and 43 appearances from 1997-11-01 through 2024-11-13. The registered fit used 654 stances from 336 questions and 41 appearances after additional host and cohort checks. |
| `labels-sealed.csv` | Same fields plus window. W_A (2025-04-17 through 2025-12-31) has 11 eligible stances on 4 questions. W_B (2026 within the registry freeze) has 119 on 86. |
| `host-topics-train.csv`, `host-topics-sealed.csv` | Host topic, parent and coding source for 347 TRAIN and 173 evaluation questions. Evaluation includes paired questions without eligible stances. |
| `framing-train.csv`, `framing-sealed.csv` | Invitation, tone and question type for those same questions. The evaluation framing codes were collected after the registered comparison. |
| `stance-proposals.csv` | All 917 TRAIN proposals with extractor signs, three verifier votes, decision and eligibility reason. |
| `occasion-train.csv`, `occasion-sealed.csv` | Pre-answer occasion and medium codes for 44 TRAIN and 10 evaluation episodes. |
| `registry-public.csv`, `coverage.csv` | Registry of 199 sources and pairing status with reason codes for all 31 evaluation sources. |
| `p3-state.json`, `p3-fit-receipt.json` | Registered P3 numeric state and verification digests for the 84-cell TRAIN fit. |
| `p11-state.json` | Frozen 206-cell TRAIN framing model with the TRAIN comparison receipt hash. |
| `models.json` | Rolling TRAIN and aggregate evaluation metrics, comparison roles and W_C registration hash. P5 has no available metrics. |
| `code-refs.json`, `SHA256SUMS` | [P3 source](https://github.com/umgbhalla/interview-stance-forecasting) and registration references, plus a checksum for each of the other 17 release files. |

### Keys and codes

In the two label files, each row has a unique `stance_id`. The `source_id` identifies an answer turn. Group by `question_id` for question weights and `appearance_id` for deduplicated appearances. `episode_id` identifies the original episode and `date` is ISO 8601. Keep IDs as strings. The `sign` values -1, 0 and 1 denote negative, neutral and positive respectively. TRAIN contains 224 negative, 15 neutral and 431 positive labels. `answer_topic_code` describes the labelled stance and is outcome-side information. `host_topic_code` and `host_parent_code` come from host-only coding. Codes use the bank pinned in the code references.

Join topics and framing on `question_id`. Their `source` field records whether coders agreed or a resolver decided. Match occasion records using episode, appearance and date. In the registry and coverage files, `source_id` identifies a registered source. Join that field to `episode_id` in the label and occasion tables.

For TRAIN proposals, `no` means reject and `yes:-1`, `yes:0` and `yes:1` record the verifier's retained sign. The decision records rejection, unresolved sign or acceptance before eligibility filtering. Among resolved proposals, the first applicable exclusion is off-target, X topic or N01 topic. Join eligible proposals by stance ID.

The P3 cells identify parent, leaf and occasion. The arrays `mass` and `outcomes` give each cell's total question weight and weighted negative fraction. The fitted `alpha` and `system` arrays use that same order. All four array digests and the kernel reconstructed from the ordered cells match the registration. The full file hash also pins cell names. Full reproduction of the cohort requires private screening inputs.

## Transformation and prediction

Language models were used only for data transformation. An Opus 5.5 coder extracted stance proposals. Three blind Sonnet 5.5 verifiers voted on each. At least two yes votes retained a proposal, and at least two matching yes-vote signs resolved its sign. Three yes votes count as strong and two as weak. The eligibility screen removes unresolved, off-target, X-prefixed and N01 answer labels. Some verifier outputs were byte-identical. File hashes alone cannot establish independent runs.

Separate Opus and Sonnet coders saw the host question and up to two prior host turns. A blind Opus resolver handled disagreements. The coders agreed on 277/347 parents and 232/347 exact codes. The registered analysis maps host X and N codes to missing. Answer text, answer topics, verifier votes and language model forecasts are excluded from predictors.

P3 is a partially pooled logistic model with effects for topic parent, nested leaf, occasion and their topic-by-occasion interactions. Each represented question has unit total weight across its eligible stances. The fit uses a Laplace approximation and 24-point Gauss-Hermite integration. Both evaluation windows used the same frozen TRAIN fit.

## Question framing on TRAIN

P11 adds the direction of the invitation (negative, neutral or positive), tone (hostile, neutral or warm) and question type (opinion, story, fact or none) to P3. Before blind resolution, TRAIN coder agreement measured by Cohen's kappa was 0.755, 0.808 and 0.821 respectively.

The estimated probability of a negative stance was **16.4 percentage points higher for negative than positive invitations** (95% appearance-bootstrap interval +7.8 to +25.6 points). The comparison holds other features fixed and averages over the 336 TRAIN questions. Only one of 184 otherwise matching groups contained both invitation types. Most of this contrast relies on extrapolation. It does not establish that rewording a question would cause the change.

Rolling TRAIN log loss was 0.5725 for P11 and 0.5771 for P3. The gain of 0.0046 fell below the selection margin of 0.0306. The registered future W_C comparison retains P3 versus uniform alone, at the first complete interview date reaching at least 60 eligible questions after 2026-12-12.

## Validation and limitations

On 50 reserved TRAIN turns, the labeller retained 122 of 127 proposals. Against a blind five-coder panel, sign agreed on 116/118 matched stances. Passage-level presence agreement was 48/50 (Cohen's kappa 0.8645). Negative precision was 38/41 and recall 38/45. Neutral precision and recall were each 2/4. Positive precision was 76/77 and recall 76/89. These comparisons use a model-based reference. They cannot detect stances missed by every coder. Span matching can conflate targets or split paraphrases. Reported speech, irony, ambiguous attribution and short replies are recurrent failure modes. The validation sample excluded unverified captions and legacy turns.

The registered comparison used only M0 (uniform) and M1 (P3). The additional P7a and P8 results are secondary and exploratory, respectively. The registered evaluation covered 90 questions from eight appearances. Pooled question-weighted log loss was 0.5811 for P3 and 0.6044 for the constant one-third baseline. The paired difference was -0.0233 with a 95% appearance-bootstrap interval of [-0.0929, -0.0031]. Lower is better. The interval cleared the registered threshold narrowly. Calibration error was higher for P3 (0.092 versus 0.046). This measure alone does not establish the direction of the error.

Only 10 of 31 registered sources yielded pairs. Thirteen were unreadable and eight lacked a verified link. One appearance supplied 127 of 173 paired questions. Eight appearances contributed eligible questions and the first window contained only four questions. A bootstrap over eight appearances is coarse. Entertainment and podcast appearances dominate the evaluation. Results may not transfer to hearings or other settings. Some source captions remain unverified.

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

## Licence

This release is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The licence does not cover the underlying interviews or transcripts.
