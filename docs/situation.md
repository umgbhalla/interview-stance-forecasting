# Ben Affleck · Interview context and the if–then comparison

**No real prediction estimates.** R6 was retired after the [Gold100 recall check](../report/gold100-recall.md). Only synthetic labels enter this comparison. The estimand for a future approved run is the sign of one known person's answer to a new question, scored per answer.

## Why the interview happened

The [private appearance table](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/blob/8b2eeba9c727041a57fa5ca489c8813787fdcac6/runs/2026-12-12-dp-data/data/derived/ben-affleck/appearance_context.parquet) covers all 47 original TRAIN appearances. Its SHA256 is `aa4b1089b4f9f81b2d94f311f61a587a7272c2cec508402311abade6a1f4c03f`. The independent host inventory contains 119 distinct questions from 22 appearances before screening. The March 2004 Larry King interview contributes 42 of them.

| Primary occasion | TRAIN appearances | With questions | Questions |
|---|---:|---:|---:|
| Press tour | 27 | 16 | 88 |
| Advocacy | 6 | 1 | 8 |
| Political event | 5 | 3 | 14 |
| Retrospective | 2 | 1 | 8 |
| Awards campaign | 1 | 0 | 0 |
| Career news | 1 | 1 | 1 |
| Crisis response | 1 | 0 | 0 |
| Sports fan | 1 | 0 | 0 |
| Other or unknown | 3 | 0 | 0 |

Press tours account for 57.4% of appearances and 73.9% of questions. One more appearance has a secondary tour, giving 28 promotional flags. Question weighting emphasizes a few long interviews. Four primary occasions have no host questions here.

[Appearance coding and source URLs](../configs/ben-affleck-situations.csv) and [release sources](../configs/appearance-releases.csv) are provisional metadata judgments. The builder joins by primary appearance ID, validates the closed vocabularies and derives signed offsets. The manifest day can be an upload or republication date. For example, New Again is a retrospective. The December 2012 Face the Nation appearance is primarily advocacy. The October 2021 festival premiere of The Tender Bar is outside the release window and remains other or unknown.

- Use the first US theatrical opening. A press tour requires a title and an appearance from 60 days before through 30 days after release. Positive `days_to_release` means the opening is still ahead. The [Hollywoodland date](https://www.wikidata.org/wiki/Q1138011#P577) uses Wikidata. Missing US qualifiers and rate limits required a fallback to The Numbers domestic release listings for the other films. No LLM inferred dates.
- Crisis responses require a sourced trigger at most 30 days earlier. The Stern coverage date uses the [December 15 CNN report](https://abc17news.com/entertainment/cnn-entertainment/2021/12/15/ben-affleck-says-he-felt-trapped-in-his-marriage-to-jennifer-garner/). The career trigger uses the [Artists Equity launch announcement](https://redbirdcap.com/wp-content/uploads/2022/11/Press_Release_Artists_Equity_11.20.pdf). No private-life timeline or answer text enters the model.
- Initiator is inferred from booking context. Eight event-driven, eight outlet-initiated, 27 promotional and four unknown. Host stance is an assumed prior from the show and interview framing. Eleven friendly, two adversarial and 34 neutral. These require independent review. No observed response determines the prior.
- The v2 registry freeze 01 has 31 sealed candidate IDs. Its metadata does not include reviewed occasions. The 47-row TRAIN table has no sealed IDs. The sealed tour share is **unknown**. Do not impute it from a title, medium, or single-member tour ID. No held-out transcript or outcome was accessed.

## Freeze 01 extension

The provisional merge includes 73 distinct TRAIN IDs after verifying their dates and lane membership against registry SHA256 `105edfe35010c1358cce264791dd41b9197c554ee588f4f3c64ef5f8055a5f03`. The table below keeps 71 after folding two legacy caption aliases into their publisher hearings. The 2013 upload now maps to the December 19, 2012 House hearing. The March 26, 2015 Senate opening maps to the full hearing. Both legacy IDs remain in `legacy_alias`. Other cross-lane aliases await review. Keep this table outside fitting.

| Primary occasion | Original | Broadcast | Print | Government | Total |
|---|---:|---:|---:|---:|---:|
| Press tour | 27 | 2 | 7 | 0 | 36 |
| Advocacy | 4 | 2 | 0 | 5 | 11 |
| Political event | 5 | 1 | 0 | 0 | 6 |
| Awards campaign | 1 | 1 | 2 | 0 | 4 |
| Career news | 1 | 1 | 0 | 0 | 2 |
| Crisis response | 1 | 0 | 0 | 0 | 1 |
| Sports fan | 1 | 1 | 0 | 0 | 2 |
| Retrospective | 2 | 0 | 0 | 0 | 2 |
| Other or unknown | 3 | 3 | 1 | 0 | 7 |

Run `scripts/merge-appearance-context.py` after placing each lane's pinned `appearance_context.parquet` under `data/derived/ben-affleck/ingest-v2/{broadcast,print,gov}/` with `gov/verified_hearing_aliases.csv` and the registry in `ingest-v2/freeze-01/`. The output is `ingest-v2/appearance_context_hearing_dedup.parquet`, SHA256 `5b25e9882514806b56078d1afbc29073e2707447bedfd291aff655e9db7debbb`. The merge preserves the submitted promotional field and recalculates it from either tour tag. Fresh Air on January 15, 2013 is an awards appearance outside the release window. CNN-240884 has a secondary tour. These are the only two overrides.

## Synthetic control results

Each control has 24 dated appearances with two topics per appearance, alternating promotion and one tour per appearance. There are 36 outer answers across 18 validation appearances. Fixed orthogonal topic vectors stand in for BGE. Lower binary log loss is better.

| Control | B1 | B3 | Additive | Interaction | One-SE choice in all folds |
|---|---:|---:|---:|---:|---|
| Sign reverses with promotion | 0.6932 | 0.6941 | 0.6931 | 0.1342 | Interaction |
| Topic determines sign | 0.0148 | 0.1642 | 0.1741 | 0.1741 | B1 persistence |

These controls verify selection behavior only. No individual effect can be estimated from them. See board #5001, #5011, #5033 and #5035. The first implementation duplicated topic columns when crossed with a constant field. That changed the penalty and gave a spurious topic-only difference. The correction recorded in #5037 centers the situation indicators in each training prefix. The table reports the corrected replay.

For each attribution track use three expanding date windows with at least five warmup dates. Require eight dates in the track. Within these windows, fit, select and evaluate each medium separately. B1 uses the prefix mean or latest topic sign shares. B3 uses 10, 5 or 3 distinct earlier questions. Both reuse the ladder's question votes. The logistic models use one row per answer and C of 0.01, 0.1 or 1. Main effects are host topic leaf, medium, primary occasion, promotional flag, host stance prior and initiator. The interaction adds the product of each topic indicator with each centered situation indicator. A medium effect is unidentifiable within a single medium. Models estimate no cross-medium effects here.

The first candidate in that order within one episode-bootstrap standard error of the lowest inner log loss wins. Under two inner validation episodes use the first candidate. Empty history gives one third negative. A single training class gives logistic forecasts the Jeffreys-smoothed negative rate. Outer losses and Brier scores use each answer. Resample fixed paired losses over tours 1,000 times with seed 0 and omit intervals with fewer than two tours.

Before pooling, `mode_checks` requires verified SAME_ITEM links, aligned polarity and one consistent sign per item and appearance. It discards conflicting signs and compares two mode rows across three signs by enumerating tables with fixed margins. This exploratory check cannot establish equivalence by failing to reject a difference. No verified cross-mode item links were available. Neither captions and publisher text nor junkets and political news were pooled.

## MediaSum peer scope

The local scan covered 463,596 unique MediaSum transcript IDs across the three distribution files. 463,594 dates preceded April 17, 2025. The project cutoff applies independently of the MediaSum file names. The screen retained 19,323 documents for candidate interviewer matching. The seven host names were Larry King, Tucker Carlson, Paul Begala, Robert Novak, James Carville, Christiane Amanpour and Don Lemon. These were CNN leads from the Affleck speaker inventory. This screen cannot rule out matches under other hosts.

| Same interviewer and overlap with Ben Affleck | One | Two | Three | Four | Five or more |
|---|---:|---:|---:|---:|---:|
| Distinct broad issues (Iraq, Bush, Kerry, Congo) | 240 | 65 | 11 | 0 | 0 |
| Distinct question patterns from 11 rules | 23 | 0 | 0 | 0 | 0 |

Counts are respondent name labels. The four broad issues alone can never meet a five-item threshold. For the narrower screen, require an adjacent host question and named nonempty reply, reject explicit clip markers and expand surnames only when locally unique. Match on host and question cue, then count distinct cues once per respondent across hosts. Only question text supplies the cue. Same-name collisions, introductions, missing aliases and paraphrases can affect counts. A question pattern cannot certify shared target, dimension, polarity and response scale. **Zero candidate peers reached five cues. The true count of canonical five-item overlaps is unknown.** No peer model, scraping, external tagging or IRT fit followed.

## Offline replay

Run from the repository root on Hyperion. The first command needs the frozen manifest, splits, appearance mapping and host_inputs_v3. The second uses generated fixtures alone. The third reads the local research-only MediaSum distribution and emits aggregate counts.

```sh
uv run --offline --locked --all-extras python scripts/appearance-context.py
uv run --offline --locked --all-extras python scripts/situation.py
uv run --offline --locked --all-extras python scripts/peer-scope.py
```
