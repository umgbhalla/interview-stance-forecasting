# Datasheet for Ben Affleck Interview Stances

## Purpose and population

This benchmark asks how often an eligible stance in a later answer is negative given the host question and interview occasion. It describes public answers attributed to one interviewee. It cannot estimate whether he will express a stance or infer private beliefs. Do not use it for personal assessments or decisions about individuals.

## Collection and selection

The project used existing speaker-labelled English text from interviews, broadcasts and hearings. Coverage depends on which sources were available, readable and attributable. The registry lists 168 TRAIN and 31 later source IDs, including aliases. Only ten later sources yielded linked turns. Some captions remain unverified. Entertainment and podcast appearances dominate the later sample. No transcript, quotation, evidence span or free-text target is distributed. Identifiers can link back to public appearances. The subject is identifiable.

## Annotation and quality

Opus proposed stances. Three blind Sonnet verifiers voted on each proposal. At least two had to accept it, with a majority sign among accepting votes. The analysis retained resolved, on-target, eligible items. Independent host coders used host text alone. A third coder resolved disagreements. Occasion codes came from pre-answer metadata. In a fresh 50-turn TRAIN check, a five-model panel agreed on stance presence for 48 turns and on sign for 116 of 118 matched stances. Shared omissions, irony, reported speech and speaker attribution remain sources of error.

## Units, splits and joins

| Configuration | Rows and keys | Use |
|---|---|---|
| `train_folds` | 670 stances on 347 questions, keyed by `stance_id` | Exclude fold -1. Use fold 0 for warmup. Fit on folds 0 through k-1 before predicting fold k for k = 1 through 4. |
| `sealed_2026` | 130 eligible stances on 90 questions across eight appearances | Historical test across both W_A (2025) and W_B (2026). Its outcomes are public. |

Join host features by `question_id` and occasions by `episode_id`, `appearance_id` and ISO date. Registry and coverage `source_id` match label `episode_id`. Label `source_id` identifies an answer turn. Keep appearances together. Treat host X and N codes as missing for P3. Evaluation framing was added after the registered test.

Predict one probability per question. For each stance, -1 counts as negative and 0 or 1 as nonnegative. Average losses within question and then across questions. Exclude answer topics, identifiers, signs, stance counts and votes from predictors. The scored sample conditions on an eligible stance, so selection and attribution errors affect the result.

## Distribution and maintenance

The [dataset](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances) provides coded tables under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The licence excludes source interviews. Cite a specific Hub revision and verify its SHA256SUMS. The Croissant metadata describes the CSV tables. For corrections, contact the maintainer through [repository issues](https://github.com/umgbhalla/interview-stance-forecasting/issues) with IDs and the release revision. Keep source text private. Historical scores are fixed. Future confirmation requires new interviews.
