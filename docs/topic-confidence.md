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

The source census and MediaSum inventory guide acquisition only. The ranking favors families with explicit leads for several thin codes, the fewest missing episodes and years, and some passing audit evidence. A re-ask tag is a search lead. It cannot establish an independent appearance, a stance or a verified repeated claim.

| Priority and census format | Open leads | Kerry / Democrats / Bush | Iraq | Congo | Fame / tabloids | Red Sox / Boston |
|---|---:|---:|---:|---:|---:|---:|
| 1. Broadcast transcripts | 47 | 7 | 3 | 6 | 12 | 5 |
| 2. Testimony | 5 | 1 | 0 | 5 | 0 | 0 |
| 3. Print Q&A | 36 | 1 | 0 | 0 | 7 | 8 |
| 4. Junket transcripts | 42 | 0 | 0 | 0 | 6 | 2 |
| 5. Podcast transcripts | 4 | 0 | 0 | 1 | 2 | 2 |
| 6. Captions | 26 | 0 | 0 | 1 | 4 | 2 |

Use only rows with an ISO date before 2025-04-17, notes starting with `NEW` and access marked `open`. Count semicolon-separated `reasks` tags independently within each format. The 160 rows can overlap across tags. Some dates are approximate and some open leads are partial or inaccessible. Check access, the frozen registry and the original appearance before use. Never count syndication, film dialogue, or a different cut twice.

1. **Broadcast politics outside 2004 has the shortest path.** A01.1 has 12 records in four episodes and A04 has eight in three. Both cover only 2004. One later interview about both personal character and campaign conduct could clear both volume thresholds. Check Hardball on [June 7](https://www.nbcnews.com/id/wbna19110556) and [October 11, 2007](https://www.nbcnews.com/id/wbna21266726) for Bush, the 2008 race and Iraq. A01.2 needs one more episode and a sign check. Defense (P16) needs two records, one episode and an audit. The December 2012 CNN candidacy clips concern Affleck’s own ambitions and may repeat one event.
2. **Pair government appearances with Congo interviews.** Start with Amanpour (MediaSum CNN-149279, 2010, eight potential host questions), CNN-134214 (2009, one) and [Marketplace](https://www.marketplace.org/story/2014/12/08/ben-affleck-sustainable-aid-eastern-congo) if its transcript is accessible. Check CSIS (2010), House Foreign Affairs (2011) and Senate Foreign Relations (2014) in the staged government inventory. P19.1921 needs three records across at least two additional episodes, including a year outside 2012. P19.1901 needs three additional episodes even though it is only one record short. P19.1905 needs five records across at least two additional episodes. All three leaves already have passing proxy agreement. Check the 2012 House Armed Services and 2015 Senate recordings against existing footage.
3. **Print and junkets provide breadth.** [The Hollywood Reporter](https://www.hollywoodreporter.com/feature/ben-affleck-air-production-company-grammys-memes-justice-league-1235353301/) and the March 2023 CBS interview are leads for artist pay (E03.4), which needs four records, another episode and an audit. Check the 2007 SlashFilm interview about Gone Baby Gone for other filmmaking crafts (E02.5), four records and one episode short. For E05.2 and E05.3, seek three more records across two additional interviews per code. CNN-279941 on reviews of Batman v Superman is a lead for E05.3. Verify a host prompt first. S01 needs three records across two more episodes. Most Boston tags concern place or film setting. Confirm sports content before counting them.
4. **Podcasts and captions are backups.** Check the 2021 Awards Chatter podcast for Congo questions before adding more commentary clips. CNN-287345 reviews a Deflategate outburst and may recycle commentary. A replay supplies no independent evidence.

Of 119 MediaSum transcripts with an Affleck speaker label, 100 are marked new. Only 24 of those have both a non-clip turn and a preceding host-question count above zero, across 22 dates. Exclude mention-only rows. These leads may overlap with the census and are not added to its counts. No candidate was ingested or scored here.

Metadata on Hyperion, SHA256

- `research/source_census.csv` — `31ffeedd7c751c7607ac273dcf352a9f5c4328840abc4af39eeeedae836e0449`
- `research/mediasum_affleck.csv` — `10b96a7465f7c44e329e73fdcef7d7e00c41a948dd7ec5434e9367d20db37149`

An audit can be the limiting factor. E05.1 needs just one additional record and one episode for volume but currently has 0/1 agreement. One more agreement in the same audit would yield only 1/2. No new interview guarantees a passing bin.

## Reproduce

Run `uv run --offline --locked --all-extras python scripts/topic-confidence.py --tables data/derived/ben-affleck` with the frozen split, original R6 T1, #4938 labels and sibling `data/raw/ben-affleck/gold100-passages.csv`. By default the two reference CSVs, Gold100 and the blind audit are read from the primary Hyperion checkout. Override the root with `--primary`. The script checks input hashes and TRAIN membership. It exports aggregate counts only.

Unprefixed columns use the 295 retained records. `inventory_` includes the four removed records for reconciliation. `eligible_` restricts to #4938 host-linked records. `repeat_episodes` counts answer episodes beyond the first. `host_reasks` independently counts host episodes beyond the first. Neither is a count of verified repeated propositions. `--claims` accepts a verified TRAIN crosswalk of source_id, item_id and polarity (+1 or −1). Each record votes once per item in canonical orientation. Reversing the sign also reverses its audit grade.
