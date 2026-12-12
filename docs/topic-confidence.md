# Ben Affleck · Which topics have enough TRAIN evidence?

**Hold conclusions about Ben Affleck’s views.** R6 matched six of 58 Gold100 stances. All six signs agreed, but the independent recall check (#4973) found just 2/30 negatives and 4/26 positives. Even among the 45 in-turn stances, only six matched. The sample deliberately excludes earlier review material, so these rates describe this check only. Read “confident” as the requested evidence bin. It is unsafe to treat these bins as reliable predictions of personal beliefs.

**Film craft and career decisions have the most repeatable coverage.** Directing appears in 18 retained answers across five interviews and five years. Fifteen are positive and three are negative. Host questions about directing recur across five interviews. Project choice appears in 13 answers across seven interviews and six years. The host-linked subset retains both topics. These figures describe the sampled answers. They cannot establish how Ben Affleck will answer a new question.

**No repeated canonical claim is established yet.** A stance toward one film or candidate does not transfer automatically to another. The [full table](../reports/topic-confidence.csv) covers all 83 [bank codes](../research/topic_bank.csv), including absent codes. It keeps answer topics separate from the 119 independently coded host questions. The 50 reference-only pilot rows are ineligible for canonical item linking. No verified claim crosswalk was available for this run.

## What passes the rule

The three bins were posted in #4939 before aggregation. Confident requires at least eight records, four episodes, two distinct calendar years and observed sign agreement of at least 80%. Otherwise, three records **or** two episodes qualify as thin. The rest are unusable. Missing agreement cannot pass. The rule measures evidence volume and label agreement. It does not require consistent direction or establish predictive accuracy.

| Scope | Records | Negative / neutral / positive | Confident | Thin | Unusable |
|---|---:|---:|---:|---:|---:|
| R6 inventory | 299 | 74 / 8 / 217 | — | — | — |
| Retained after four exclusions | 295 | 72 / 8 / 215 | 18 | 28 | 37 |
| Eligible for host prediction | 141 | 35 / 4 / 102 | 9 | 19 | 55 |

The exclusions remove two film clips and two imitated viewpoints. No sign was flipped. The 141 records cover 88 distinct questions. The 295 describe all retained answers, including answers without a usable host question. Parent totals include descendants once. Adding the parent and leaf rows double-counts evidence. The bin counts refer to codes, not independent findings. Excluded and non-substantive categories remain outside modelling and acquisition.

### All 18 passing codes on retained answers

The last column shows the result when restricted to eligible records. Audit cells show matches over comparable signs. A dash means no comparable sign. Re-asks count additional distinct host interviews after the first one about that topic.

| Code and topic | Records | Episodes | Years | Host re-asks | − / 0 / + | Proxy | Gold100 | Eligible bin |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| P19 International affairs and foreign aid | 19 | 6 | 5 | 0 | 8 / 0 / 11 | 7/7 | — | thin |
| A01 Political figures | 26 | 6 | 3 | 3 | 4 / 0 / 22 | 4/4 | — | confident |
| A06 Confidence in institutions | 10 | 5 | 5 | 0 | 2 / 0 / 8 | 1/1 | — | thin |
| E01 Specific works | 40 | 14 | 8 | 7 | 0 / 0 / 40 | 8/9 | 1/1 | confident |
| E01.1 Overall quality or success of a work | 12 | 6 | 5 | 2 | 0 / 0 / 12 | 2/3 | 1/1 | confident |
| E01.2 Story, genre and themes | 15 | 9 | 5 | 1 | 0 / 0 / 15 | 4/4 | — | confident |
| E01.3 Fictional characters | 8 | 4 | 3 | 1 | 0 / 0 / 8 | 2/2 | — | thin |
| E02 Filmmaking crafts | 50 | 8 | 8 | 7 | 7 / 0 / 43 | 6/6 | 2/2 | confident |
| E02.1 Acting performance | 10 | 5 | 5 | 1 | 0 / 0 / 10 | 2/2 | — | thin |
| E02.2 Acting practice and preparation | 9 | 4 | 4 | 1 | 3 / 0 / 6 | 1/1 | — | thin |
| E02.3 Directing | 18 | 5 | 5 | 4 | 3 / 0 / 15 | 2/2 | — | confident |
| E02.4 Writing and adaptation | 9 | 4 | 4 | 2 | 1 / 0 / 8 | — | 2/2 | thin |
| E03 Film industry and business | 10 | 6 | 5 | 0 | 5 / 0 / 5 | 1/1 | — | thin |
| E04 Career and working life | 38 | 10 | 9 | 9 | 4 / 2 / 32 | 4/4 | 1/1 | confident |
| E04.1 Project choice and career direction | 13 | 7 | 6 | 7 | 3 / 1 / 9 | 2/2 | 1/1 | confident |
| E04.2 Collaboration and working relationships | 18 | 5 | 5 | 2 | 0 / 1 / 17 | 1/1 | — | thin |
| E05 Fame and media | 19 | 4 | 4 | 3 | 15 / 2 / 2 | 1/2 | 2/2 | confident |
| S03 Values and character | 20 | 8 | 5 | 1 | 6 / 1 / 13 | 6/6 | — | thin |

International affairs (P19) illustrates the difference between answering and being asked. Its 19 answers span six episodes, but the reviewed host questions occur in just one episode. Foreign aid (P19.1901) has seven positive records from one episode. The evidence for a stable view across interviews is thin. Film industry and business (E03) passes the rule with five positive and five negative answers. A directional conclusion would be unwarranted.

## Agreement and limitations

Both comparison sets were coded by blind Opus proxies. Neither supplies human approval. These are unweighted, matched-record diagnostics. They cannot measure missed stances, correct sampling bias or validate the extraction pipeline.

- The 50-row audit has 48 numeric signs. R6 agrees on 45/48 including 19/21 eligible comparisons. The two missing signs stay missing.
- Gold100 has 58 gradable stances in 38 of 100 passages. Only 45 spans occur inside the pinned answer turns after whitespace normalization. The full-source check (#4974) located four before and nine after the frozen answer. Exclude them from in-turn alignment. Only six stances match retained R6 evidence, all six eligible and all six in agreement. This tiny overlap means 6/6 is especially poor evidence for corpus-wide accuracy. Passage IDs end in zero while R6 IDs contain quote offsets. Match episode, host question, turn and leaf, then require one normalized token sequence to contain the other. Reject ambiguous matches on either side. Sign never selects a match.
- As pre-stated, a code uses Gold100 when a matching sign exists and otherwise the 50-row proxy. **Fourteen of 18 passing codes rely on one or two deciding checks.** Overall work quality (E01.1) passes on 1/1 despite 2/3 in the other audit. Fame and media (E05) passes on 2/2 despite 1/2. Treat both as fragile. Negative statements may be under-extracted, so even 40/40 positive records on specific works cannot establish uniform approval.

## Acquisition priorities

Rank by the smallest evidence gap a new independent appearance could close, conditional on a genuine match to the topic. Require explicit subject matter in the metadata. Treat titles as leads only. Multiple uploads of one appearance contribute at most one episode. No candidate below has been added to TRAIN.

1. **Congo interviews, hearings and policy panels.** Start with Amanpour (MediaSum CNN-149279, 2010, eight potential host questions) and CNN-134214 (2009, one). Combine these with distinct CSIS (2010), House Foreign Affairs (2011) and Senate Foreign Relations (2014) appearances in the government inventory (#4965). P19.1921 needs three records across at least two additional episodes, including a year outside 2012. P19.1901 needs three additional episodes even though it is only one record short. P19.1905 needs five records across at least two additional episodes. These three leaves already have passing proxy agreement. Check the 2012 House Armed Services and 2015 Senate recordings for duplicate appearances before counting them.
2. **Political interviews outside 2004.** A01.1 has 12 records in four episodes and A04 has eight in three. Both cover only 2004. One qualifying later interview about both a politician’s character and campaign conduct could clear both thresholds. A01.2 also needs one more episode and a sign check. The December 2012 candidacy clips (CNN-198034, CNN-198036 and CNN-198088) concern Affleck’s own ambitions and may repeat one event. They do not close these gaps.
3. **Film interviews and print Q&A.** CNN-200113, the 2013 BAFTA press conference (#4975) and the 2013 Fresh Air interview about Argo (#4953) are leads for historical accuracy (E01.4), which needs five records, two episodes and an audit. CNN-200113 includes a clip. Keep only direct responses. CNN-279941 on reviews of Batman v Superman is a lead for E05.3, which needs three records in at least two more episodes. Verify a host prompt first. Other filmmaking crafts (E02.5) need four records and one new episode. Check the 2007 SlashFilm interview about Gone Baby Gone (#4975) for craft questions.
4. **Sports interviews.** S01 needs three records across two more episodes. Verify original interviews about the Red Sox or Patriots. CNN-287345 reviews a Deflategate outburst and may recycle commentary. A replay supplies no independent evidence.

The MediaSum metadata snapshot (`research/mediasum_affleck.csv` on Hyperion, SHA256 `10b96a7465f7c44e329e73fdcef7d7e00c41a948dd7ec5434e9367d20db37149`) has 119 speaker-labelled transcripts. Of the 100 marked new, 24 have both a non-clip turn and a preceding host-question count above zero, across 22 dates. These are upper bounds before attribution and appearance deduplication. Exclude mention-only rows. The broader source census was unavailable at this cut. The government and print leads come from the staged manifests in #4965 and #4975. Political interviews rank highly on potential yield, but the current inventory does not establish a qualifying new political interview.

An audit can be the limiting factor. E05.1 needs just one additional record and one episode for volume but currently has 0/1 agreement. One more agreement in the same audit would yield only 1/2. No new interview guarantees a passing bin.

## Reproduce

Run `uv run --offline --locked --all-extras python scripts/topic-confidence.py --tables data/derived/ben-affleck` with the frozen split, original R6 T1, #4938 labels and sibling `data/raw/ben-affleck/gold100-passages.csv`. By default the two reference CSVs, Gold100 and the blind audit are read from the primary Hyperion checkout. Override the root with `--primary`. The script checks input hashes and TRAIN membership. It exports aggregate counts only.

Unprefixed columns use the 295 retained records. `inventory_` includes the four removed records for reconciliation. `eligible_` restricts to #4938 host-linked records. `repeat_episodes` counts answer episodes beyond the first. `host_reasks` independently counts host episodes beyond the first. Neither is a count of verified repeated propositions. `--claims` accepts a verified TRAIN crosswalk of source_id, item_id and polarity (+1 or −1). Each record votes once per item in canonical orientation. Reversing the sign also reverses its audit grade.
