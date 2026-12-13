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
- config_name: train_folds
  data_files:
  - split: train
    path: benchmark/train.csv
- config_name: sealed_2026
  data_files:
  - split: test
    path: labels-sealed.csv
language:
- en
tags:
- tabular
- research
- stance-detection
---

# Ben Affleck Interview Stances

Version 2.1 includes TRAIN and completed evaluation labels for Ben Affleck's public answers, host-side annotations and two frozen model states. P3 estimates the probability that an eligible, on-target stance will be negative given the host's topic and the occasion. It conditions on a stance being present. It cannot tell whether the person will answer, what words they will use or what they privately believe.

Use the release to study annotation reliability and topic coverage. Avoid personal assessments, individual decisions or treating inferred labels as quotations. The study does not establish performance for other speakers.

## Reproduce the benchmark

The [datasheet](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/blob/main/datasheet.md) describes sampling, annotation and limitations. [Croissant metadata](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/resolve/main/croissant.json) describes all 13 CSV tables. Download the repository snapshot at one revision and run the [standalone Python scorer](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/blob/main/benchmark/score.py) from the snapshot root. Keep `benchmark/train-folds.csv` beside the script.

| Hub configuration | Submission | Uniform log loss | P3 log loss |
|---|---|---:|---:|
| `train_folds` | 149 validation questions over four rolling folds | .598445 | .577082 |
| `sealed_2026` | 90 questions across W_A and W_B, including 2025 | .604424 | .581090 |

For `train_folds`, join by `question_id` or use the included fold column in `benchmark/train.csv`. Drop fold -1. For each k from 1 through 4, fit on folds 0 through k-1 and forecast fold k without updates. Use pre-answer features only. For `sealed_2026`, fit once on all nonnegative TRAIN folds. The historical outcomes are public. Reuse cannot supply independent confirmation.

Submit exactly two columns, `question_id,p_neg`, with one finite probability from 0 to 1 per required ID. Average binary log loss over eligible stances within each question, then over questions. The [reference scores](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/blob/main/benchmark/reference.json) include Brier score and ten-bin calibration error. To check uniform on TRAIN with Python 3, run these commands in the downloaded snapshot.

```sh
python - <<'PYTHON'
import csv
with open("benchmark/train-folds.csv") as src, open("submission.csv", "w", newline="") as dst:
    out = csv.writer(dst)
    out.writerow(["question_id", "p_neg"])
    for row in csv.DictReader(src):
        if int(row["fold"]) > 0:
            out.writerow([row["question_id"], 1 / 3])
PYTHON
python benchmark/score.py train_folds . submission.csv
```

For a retrospective submission, use `python benchmark/score.py sealed_2026 . later.csv`. The original P3 comparison used the uncalibrated model.

## Files and scope

See the [host coding guides](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/docs/codebooks/README.md) for topic and framing definitions, agreement and crosswalk limits.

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
| `code-refs.json`, `SHA256SUMS` | [P3 source](https://github.com/umgbhalla/interview-stance-forecasting) and registration references, plus a checksum for each of the other release files. |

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

Rolling TRAIN log loss was 0.5725 for P11 and 0.5771 for P3. The gain of 0.0046 fell below the selection margin of 0.0306. The registered future W_C comparison retains P3 versus uniform as its primary test, at the first complete interview date reaching at least 60 eligible questions after 2026-12-12.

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

## Can a host’s question help forecast Ben Affleck’s stance?

**A model using topic and occasion scored better than a fixed one-third probability on 90 questions from eight later appearances.** Average log loss fell from 0.6044 to 0.5811. The paired 95% interval for the difference barely excluded zero. The model’s calibration error was higher. These data offer limited evidence about a single interviewee under the conditions represented in the sample.

### What was forecast

For a new host question, suppose Ben Affleck expresses an identifiable stance on its target. What is the probability that the stance is negative? The other two signs, balanced and positive, count together for this binary outcome. A question without an eligible stance contributes to coverage counts only. The analysis cannot predict whether a stance will be expressed, what words Affleck will use or what he privately believes.

The [public dataset](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances) provides IDs, codes, signs, model parameters and aggregate results. It omits transcript text. The [benchmark guide](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/benchmark/README.md) explains how to submit one probability per question, reproduce the development folds and check the reference scores.

### From interviews to predictions

The project linked host questions to attributed answers in dated interview sources and grouped duplicate sources by appearance. An extractor proposed stances. Three blind verifiers voted on each proposal. At least two had to accept it, and a majority of accepting votes had to agree on the sign. Off-target, unresolved and excluded items were removed. Independent host-topic coders saw only host text. A third coder resolved disagreements. The occasion came from pre-answer metadata. Language models supplied annotations. The forecasters and scoring code were numerical.

The TRAIN release contains 670 eligible stances on 347 questions. The original host screen retained 654 stances on 336 questions in 41 appearances. At four rolling cutoffs (2011, 2013, 2016 and 2019), models trained on earlier appearances and forecast later ones. Validation covered 149 questions in 26 appearances. Each question carried one unit of weight divided equally among its eligible stances.

The [registered comparison](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/prereg/README.md) fixed two models before the later outcomes were opened. M0 was the simple policy selected by the one-standard-error rule on TRAIN. It gives each sign equal probability, so P(negative) is 1/3. M1, called P3 in the development tables, estimates negative probability from topic area, more specific topic, occasion and their interactions. It shares information across related groups so sparse categories can borrow strength. It had the lowest observed loss in the original TRAIN comparison. Its TRAIN advantage over the historical negative rate was uncertain.

### Registered result

Lower log loss is better. The difference subtracts M0 from M1. Only the pooled comparison determined the decision.

| Window | Questions | Appearances | M0 | M1 | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|
| W_A · 2025 from April 17 | 4 | 2 | .4343 | .3444 | −.0899 [−.1103, −.0286] |
| W_B · 2026 in the original registry | 86 | 6 | .6123 | .5921 | −.0202 [−.0940, −.0015] |
| Pooled | 90 | 8 | .6044 | .5811 | −.0233 [−.0929, −.0031] |

The [saved result](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/terminal/result.json) met the prespecified rule because the entire pooled interval was below zero. The 1,000 paired bootstrap draws resampled whole appearances, keeping related answers together. With just eight appearances the interval is coarse, and its upper limit is close to zero. W_B contributed 86 of 90 questions.

The Brier score improved from .2068 to .1988. Ten-bin expected calibration error rose from .0463 to .0923. The model’s probabilities therefore require caution. This absolute error metric cannot tell us the direction of miscalibration. The comparison establishes no advantage over every competing baseline.

### Coverage and measurement limits

Only 10 of 31 registered sources yielded pairs. Thirteen were unreadable and eight lacked a verified pairing. One appearance supplied 127 of 173 paired questions. Of those 173 questions, 62 had no proposed stance and another 21 had no eligible stance. The remaining 90 questions yielded 130 eligible stances. The [coverage ledger](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/terminal/coverage.md) documents these losses. The sample leans toward entertainment interviews and podcasts. None of the ten paired appearances was a hearing. Some caption attribution remains unverified.

The owner accepted a blind five-agent panel in place of a human hand-check for the original comparison. On 50 fresh TRAIN passages the extraction pipeline and panel agreed on stance presence in 48. Sign agreed on 116 of 118 matched claims. Negative precision was 38/41 and recall was 38/45. Only four panel references were neutral. This [model-based validation](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/paths/rolling/fresh-panel.md) cannot detect omissions shared by all coders. Errors in attribution, target or sign can affect both the training labels and measured performance.

### What further analyses showed

- **Wording.** On TRAIN, adding the direction invited by the question, tone and question type gave log loss .5725 versus .5771 for P3. The .0046 gain was smaller than one standard error (.0306). The fitted model estimated a 16.4 percentage-point higher probability for negative versus positive invitations (95% interval 7.8–25.6 points). Only one of 184 otherwise matching groups contained both kinds of invitation. The [framing estimate](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/train/framing/README.md) relies heavily on model assumptions and cannot establish causation.
- **Consistency.** The [cross-year analysis](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/train/retest/README.md) found 959 pairs with the same topic leaf and invitation. Three-way sign agreement was 63.2% versus 62.8% expected from the sign mix. Questions in a category can concern different claims. A genuine same-claim retest ceiling remains unknown.
- **Further looks at the same outcomes.** The [secondary boosted tree](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/secondary/p7/README.md) scored .5936 and the [exploratory item-response model](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/exploratory/p8/README.md) scored .5910. Both comparisons reused the original later interviews. Neither supplied independent confirmation.
- **Beyond one person.** A [separate Stance Point time split](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/stancepoint/README.md) evaluated 225 later person–recording–proposition units for 24 people. A person, proposition and time model had four-class log loss .6328 versus .8372 for a person-specific prior. Every proposition had appeared earlier. An item-only comparison left the size of the personalization benefit uncertain under equal-person weighting. This task used retrospective proposition mappings and a different target. It cannot validate the Affleck coefficients.

### A candidate for replication

A [source inventory](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/replication/README.md) identified Michael Moore as a candidate for a research replication. His filmmaking and policy interviews overlap with Affleck’s subject areas. The screen found 113 distinct question–answer pairs across 23 dates in nine active years, with 90 pairs outside the busiest date. These are candidate pairs from adjacent named turns. Attribution, replay duplication and source rights need review before use. Eligible stance yield is unknown.

### Related work

[Stance Point](https://getstancepoint.com/data) maps dated statements by named people to shared propositions. The [Supreme Court Forecasting Project](https://wusct.wustl.edu/forecast.php.html) and [Katz and colleagues](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0174698) forecast individual votes from case and historical information. [Mimir](https://huggingface.co/mdonigian/mimir-vote-predictor) incorporates vocal features, while [WWTD-2025](https://huggingface.co/datasets/LightningRodLabs/WWTD-2025) concerns events involving a public figure. [InterviewSim](https://arxiv.org/abs/2602.20294) evaluates simulated interview responses and [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) tests later survey responses. Here the unit is a host question to a named interviewee, and the outcome is the sign of an attributed stance in a later interview. This comparison is a bounded review.

### Next confirmation

[W_C](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/prereg/W_C.md) covers interviews after December 12, 2026. The first complete interview date reaching 60 eligible questions closes accrual. The primary comparison remains frozen P3 versus uniform. The [prospective addendum](https://github.com/umgbhalla/interview-stance-forecasting/blob/22453e558ba986aae2d458e0b6be3a825e71d1c6/reports/prereg/W_C-addendum.md) specifies two separate secondary tests, the invitation association and whether a calibration fitted only on earlier out-of-fold predictions reduces loss. Neither changes the primary decision. No W_C outcome is reported here.

## Licence

This release is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The licence does not cover the underlying interviews or transcripts.
