# Full-brief Opus extraction with Sonnet verification

**Candidate d fails the revised DEV gate.** No TEST scoring or scale-up. The human review is outstanding. The comparison uses the [same 50 TRAIN passages and adjudicated reference](combo-dev.md). The independent Opus agent (c) would clear both revised thresholds against that proxy, but the agent, the original grader and the adjudicator all belong to the same model family.

The Opus 5.5 API system message contains the complete pairing spec and topic bank Markdown, bank labels, output instructions and the exact #5088 directive. The user message contains a masked question and answer. All 50 receipt keys matched the reconstructed requests. Sonnet verification and one Opus second look stayed unchanged. Relative to the shorter API prompt, the full brief raised proposals from 18 to 26 and accepted stances from 14 to 21. It closes only part of the gap to the independent agent's 39 proposals.

## Gate and results

Require negative precision at least 90% and positive precision at least 85%, each with at least 70% recall. Report neutral separately. These thresholds supersede the earlier all-sign gate. The [machine-readable results](../reports/full-brief-dev.json) include the pre-verification and accepted matrices.

| Stage | Sign | Precision | Recall in turn | Recall full |
|---|---|---:|---:|---:|
| Proposed | Negative | 11/13 | 11/20 | 11/21 |
| Proposed | Neutral | Undefined | 0/1 | 0/1 |
| Proposed | Positive | 9/13 | 9/17 | 9/19 |
| Accepted | Negative | 9/9 | 9/20 | 9/21 |
| Accepted | Neutral | 0/1 | 0/1 | 0/1 |
| Accepted | Positive | 8/11 | 8/17 | 8/19 |

Each cell below gives predicted negative, neutral, positive and missed counts. Three outside-turn references enter only the full denominator. Each proposal can match one dimension. For a combined proposal, take the first matching dimension with overlapping evidence.

| Accepted | Gold negative | Gold neutral | Gold positive | Extra |
|---|---|---|---|---|
| In turn | 9 1 0 10 | 0 0 0 1 | 0 0 8 9 | 0 0 3 0 |
| Full | 9 1 0 11 | 0 0 0 1 | 0 0 8 11 | 0 0 3 0 |

Extraction already misses both recall thresholds. Of six second looks, three ended in rejection, two remained contested and excluded, and one changed a negative to neutral. Verification removed a correct negative on the warnings and a positive on working with an admired actor. It also changed the difficulty of acting to neutral. Three extra positive outputs survived, including an actor attribution error and a second film assessment.

## Cost and reproduction

The 50 Opus extraction receipts record one 21,903-token five-minute prefix write and 49 prefix hits. The pipeline includes 26 Sonnet checks and six Opus second looks. At [standard API prices](https://platform.claude.com/docs/en/about-claude/pricing), the estimate is $1.13 per 100 turns or $27.03 per 2,400 with the same cache hit rate and DEV mix. Longer gaps between calls can raise this cost.

Run `python -m decode_predict.brief_score` offline with the frozen private receipts and runs/turn-dev/full-brief/{extract,decisions}.json. The paid runner is `python -m decode_predict.transform.full_brief`. It accepts only the frozen DEV inputs and shared cache. It can issue up to four concurrent calls.

`python -m decode_predict.owner_review` exports runs/turn-dev/adjudication-for-owner.csv with opaque IDs and blank owner_real_stance and owner_sign columns. It includes all 24 disputes, hides the original coder identities and votes, and shows the requested Opus decision. Three rows have outside_turn status because the quote lies beyond the supplied passage. Keep the CSV private. The owner review and explicit approval are required before opening TEST.
