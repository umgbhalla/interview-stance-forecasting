# Canonical items, question-answer pairing, retest ceiling and corroboration

2026-12-12. Design spec for decode-predict, phase 1 (Ben Affleck). It implements plan.md "Phase 1 §3" and parts of C4,
C5, C6 and C11. Topic codes refer to [topic_bank.csv](topic_bank.csv), and the rationale is in
[topic_bank.md](topic_bank.md). Training examples use question or stance IDs with brief paraphrases.
The original host records, annotations and audit text remain private. Held-out references use manifest metadata.

Constraints that hold throughout: the final predictor is non-LLM. LLMs only transform text: Haiku at scale, after a
pilot graded by the agent. Names are masked only in LLM inputs; human artifacts use real names.

## 1. Canonical items

### 1.1 What an item is

An item is (target, evaluative dimension, response scale, polarity). The same item asked in 2004 and 2016 is one item
(plan §3). A target can have several dimensions. At `p90:q:41`, Affleck describes Bush as friendly.
At `p90:q:67`, he criticizes Bush's policies while expressing personal respect. Personal warmth (ANES
thermometer and trait form, A01.1) and performance (approval form, A01.2) have opposite signs.

Each item stores:

- `item_id`, `topic_code` (leaf or parent from the bank), and `target` (a Wikidata ID where one exists, linked
  with ReFinED as in plan C3).
- `framing_pos` and `framing_neg`: the item in both directions. Mixture-of-Minds §3.2 (arXiv 2608.06115) found
  mined ordinal items skewed to agree in 90% of cases and included every non-neutral question twice, once in each
  framing.
- `scale`: the anchor's native scale when the item has an anchor, plus our 5-point stance scale and the sign.
- `anchor`: the GSS, ANES or Pew variable and its wording, or `bank` for an item we mined.
- `anchor_match`: `same_item` (the population prior is used as B0) or `same_construct` (the prior is used only as a
  weak feature).
- `split_origin`: `train` or `test`. Items are mined separately on each split (Mixture-of-Minds §3.2).

### 1.2 Seed anchors found in the training data

Population priors are the GSS 2002 frequencies in [codebooks/gss_2002_codebook.html](codebooks/gss_2002_codebook.html)
(n = 2,765; "don't know" excluded) and the Pew 2015 topline in
[codebooks/pew_2015_beyond_distrust_topline.pdf](codebooks/pew_2015_beyond_distrust_topline.pdf). For a production
B0, use the GSS year nearest the answer date and the subgroup prior (by PARTYID) for the camp-line baseline (plan C9).

| Training question or answer | Anchor (wording) | Match | B0 prior |
|---|---|---|---|
| `p93:q:113` US diplomacy could save lives. `gov-113shrg92601:3:0:s:3` Development aid deserves priority. | GSS NATAID: "Foreign aid, are we spending too much, too little, or about the right amount on it?" | same_construct (aid priorities differ from spending levels) | too little 6.7%, about right 27.8%, too much 65.5% |
| `p2:q:266` Supports equal marriage rights. | GSS MARHOMO: "Do you agree or disagree: Homosexual couples should have the right to marry one another" (1988-2016, per Rosenfeld 2017, Socius) | same_item | GSS microdata for 2004 (not in the 2002 codebook) |
| `p90:q:10` Skeptical of gun restrictions. | GSS GUNLAW: "Would you favor or oppose a law which would require a person to obtain a police permit before he or she could buy a gun?" | same_construct | GSS microdata |
| `p90:q:10` Host asks about ideological self-placement. | GSS POLVIEWS, 7-point liberal-conservative scale | same_item | GSS microdata |
| `p2:q:118` Commends military personnel for their commitment. | GSS CONARMY: "great deal / only some / hardly any" confidence in the military | same_construct | great deal 54.8%, only some 38.2%, hardly any 7.0% |
| `p2:q:44` Dismisses tabloid accounts as unreliable. | GSS CONPRESS (confidence in the press) and Pew 2015 Q.B4 n "the national news media" | same_construct | CONPRESS: 10.2 / 47.3 / 42.5%. Pew 2015: 25% positive, 65% negative |
| `p90:q:76` Criticizes the rationale for invading Iraq. | ANES 2004: "Taking everything into account, do you think the war in Iraq has been worth the cost or not?" | same_item | ANES 2004 microdata |
| `p90:q:41` Host probes feelings toward Bush. | ANES feeling thermometer for George W. Bush | same_item (A01.1) | ANES 2004 microdata |
| `new-again-ben-affleck:q:43` Host asks whether fame confers authority. | Pew 2015 Q.B4: is "the entertainment industry" having a positive or negative effect on the way things are going in the country? | same_construct (E05.4) | 32% positive, 56% negative |
| `p90:q:43` Opposes receiving a tax reduction. | GSS TAX ("federal income tax ... too high, about right, or too low?") | same_construct | GSS microdata |

Craft and career items (E layer) have no survey anchor. At `p2:q:30`, Affleck doubts the usefulness of reviews.
Create both supportive and critical framings for that item. B0 uses the speaker's training base rate.

### 1.3 Matching procedure

Input: the resolved host question (§2.2), masked with typed placeholders (§2.1). The answer is never an input; this
is the leakage guard from notes.md [20].

1. **Proposition.** A Haiku transform writes the question as one proposition with a target and a dimension, from a
   closed schema: `{target_text, target_type ∈ bank layers, dimension, topic_code}`.
2. **Retrieval.** Embed the proposition and both framings of every bank item with bge-small-en-v1.5, the model the
   repo already uses in transform/tables.py `embed`. Keep the top 5 by cosine.
3. **Verifier.** Haiku judges each candidate as SAME_ITEM (same target, same dimension, and the answer would map
   onto the item's scale), SAME_CONSTRUCT (same target, different dimension or scale), RELATED (same topic only) or
   NONE. It must quote the span of the question that names the target, and the quote is string-matched. The verifier
   runs twice, with the item shown in its positive and then its negative framing, in random order. Labels that
   change with framing count as disagreement.
4. **Decision bands.** Thresholds are not fixed numbers. bge-small cosines run high: for 40-word transcript windows
   from different press tours the 99th percentile was 0.73 in our data (run on 34 training episodes for this note).
   Set the bands on the pilot:
   - Auto-accept: verifier SAME_ITEM in both framings, and cosine at or above τ_hi. τ_hi is the lowest value at which
     auto-accepted links have precision at least 0.95 on the agent-graded pilot, with a Wilson lower bound of at
     least 0.90.
   - Human check: cosine between τ_lo and τ_hi, or framings disagree, or SAME_CONSTRUCT on a survey anchor. τ_lo is
     chosen so that recall of true links on the pilot is at least 0.90, and the human band must stay at or below 20%
     of questions.
   - Reject: below τ_lo and verifier not SAME_ITEM.
5. **New bank items.** A question with no SAME_ITEM link becomes a candidate item. It enters the bank when it links
   SAME_ITEM to a question from another episode (agreement in both framings), or when a human approves its wording.
   Every new item's wording is human-checked before the bank is frozen.
6. **Audit.** A random 10% of auto-accepted links, drawn with known inclusion probabilities, go to the human audit
   (DSL, notes.md [19]).

Pilot loop (for this step and the §2 transforms): 60 questions, stratified by episode and medium, are graded by the
agent. At most three prompt revisions are allowed, then the prompt hash is frozen, Haiku runs on all training
questions, and the 50-row human audit follows. Held-out questions are linked only after the pre-registration freeze
(design review).

## 2. Question-answer pairing

Every rule below has an id, a definition and a worked example from our training data. The extractor writes the
fields named in each rule. C4's record schema already has `mode`, `explicit or inferred` and `evidence`; this spec
adds `question_unit_id`, `chain_id`, `relation`, `belief_class`, `target`, `off_target`, `mode` values and
`comparison_roles`.

### 2.1 Turn attribution and masking

**R1 Episode participation (PDC TSP).** Each episode gets a Target Speaker Participation class (Public Discourse
Corpus, arXiv 2609.20232). TSP-0 means the target is absent and TSP-1 means the target is only referenced; both are
excluded. TSP-2 (multi-party), TSP-3 (sole respondent) and TSP-4 (solo presentation) are kept. The PDC authors report
κ = 0.616 for the five-way label and 0.690 for include or exclude.

| Class | Training episodes |
|---|---|
| TSP-1, exclude | p1, p4, p17, p26 (CNN and Showbiz Tonight segments about him). They gave 2 records in total, which should be 0. |
| TSP-2 | p3 (DNC panel), p10 (Crossfire), rose29640 (cast table), new-again (joint interview with Matt Damon), 5a7jG-ATTYs (with Erwin McManus), -gCdhW0_5SM (Matt Damon as host) |
| TSP-3 | rose1223, p2, fresh, rose5394, p90, p93, ben-affleck, and most caption interviews |
| TSP-4, no host question | 1AXidnUv7kU (C-SPAN opening statement), Q4B8GZeW0uw (testimony), r1PtHMp71LE (award speech), 1-wFWdcirqU (WGA), TEZLryvPcrQ (talk) |

For TSP-4, derive the prompt from the event's policy issue, as in plan §3 for authored writing.
Use `question_source = event` and exclude these records from host-question items.

**R2 Speaker attribution.**

- Publisher transcripts: use the speaker labels and the per-episode host list (configs/hosts). A turn counts as the
  subject's only if its label matches the subject pattern (questions.py `publisher_pairs`). In TSP-2 episodes,
  turns by co-guests are never the subject's, even when the co-guest is famous (Matt Damon in new-again and
  -gCdhW0_5SM).
- Captions (32 training episodes, no speaker labels): use the PDC pipeline. That is faster-whisper large-v3, then
  pyannote speaker-diarization-3.1, then each segment is assigned to the speaker with the largest time overlap, then
  a decision tree picks the target (one speaker: assign; two speakers: word-share dominance; otherwise an LLM given
  the masked transcript). Verify the target cluster against a voice enrolment taken from a TSP-4 video where he is
  the only speaker (1AXidnUv7kU, C-SPAN), using ECAPA-TDNN embeddings (plan C3). PDC itself reports no human
  validation for its local pipeline (§3 of that paper). We therefore validate on 3 caption episodes by hand before
  use.
- Downloading audio from YouTube raises the terms-of-use issue in plan C1. Until C1 clears it, caption records keep
  `attribution = unverified`, which caps their grade at C (§4.2). This applies to audit rows 2, 30, 33 and 44, which
  the reviewer passed only as "Caption, no speaker label".

**R3 Masking for LLM inputs.** Mask the subject and the host by role (SPEAKER, HOST). Replace every other person
with a typed placeholder built from Wikidata occupation (P106) and position held (P39), plus a per-episode index.
At `p2:q:110`, the host asks about backing Kerry. Substitute `[POLITICIAN_1: US senator, 2004 presidential
candidate]` for the name. Generic masking lost the target and returned an unspecified code. The leakage placebo
in notes.md (rank 2) still applies. Tags must not beat the embedding on scrambled-name questions.

### 2.2 Question units, follow-ups and answer spans

**R4 Question unit.** A host turn yields one or more question units. A unit is an interrogative clause, or a
declarative that the host offers for response (Clayman and Heritage: prefaced and statement-form questions;
"Questions in Broadcast Journalism", clayman.scholar.ss.ucla.edu). Compound questions are split. The preface is kept
as features, never as the item: `preface` (yes/no), `negative_interrogative`, `presupposition_hostile`
and `follow_up`. These are the indicators of initiative, directness, assertiveness and adversarialness in Clayman
and Heritage 2002 (J. Communication 52(4)) and go to @dp-content as question features. At `p2:q:156`,
the host portrays fandom as painful and seeks agreement. Code one negative interrogative with an assertive preface.

**R5 Follow-up chain.** A host unit joins the previous chain if any of these holds:

- (a) Ellipsis without a new target noun phrase. Examples include a prompt about running (`p2:q:106`),
  clarification (`rose5394:q:154`), a choice (`p2:q:246`) and adaptation (`p2:q:44`).
- (b) A pronoun or demonstrative refers to the previous answer. At `p2:q:49`, the host asks about a personal effect.
- (c) The verifier links a follow-up to the head with SAME_ITEM. At `p90:q:43` the host rechecks the
  attitude toward Bush raised at `p90:q:41`.

The chain's question text is the head question plus the resolution. Its answer span is the union of the subject's
turns until a unit that starts a new chain. Host acknowledgments (`p2:q:339`) never end a span.
Use N02 after resolution fails within three prior host turns. Of 39 v2 residual
questions, 26 are eight words or fewer, and most of them resolve under (a) or (b).

**R6 Answer relation (CLARITY).** Each pair gets a relation label from Thomas et al. 2024 (arXiv 2409.13879, Findings
of EMNLP; the reference set for SemEval-2026 Task 6). Clear Reply is Explicit. Ambivalent is Implicit, General,
Partial, Dodging or Deflection ("starts on topic but shifts the focus and makes a different point than what is
asked"). Clear Non-Reply is Declining, Claims ignorance or Clarification. The task paper reports inter-annotator κ of
0.97 for Clear Reply against Clear Non-Reply and 0.65-0.71 for Ambivalent, so only the three-way level is a gate. For
the 9-way label we expect noise, especially General vs Implicit (κ 0.43). Bull's typology (Bull and Mayer 1993,
Political Psychology 14(4)) gives the finer reasons for non-replies, such as "attacks the question" and "makes
political point".

- Deflection (`p10:q:206`). A question about Kerry elicits praise for a documentary. Code the film
  evaluation E01.1 and retain `off_target = true` for the question.
- Political point (`p90:q:43`). A personal question prompts criticism of wartime tax cuts.
  Code P01.107 with `off_target = true`.
- Self-initiated question (`p93:q:123`). A location prompt leads to mockery of a ticket-sales allegation.
  Use `question_source = self` with no host-question link for the digression.
- Implicit (`p2:q:288`). The script idea remains too vague for an outline.
  The implied answer is negative but conveys no quality judgement (audit row 43, sign 0, E02.4).

### 2.3 Belief-bearing filter

**R7 Belief class.** InterviewSim (arXiv 2602.20294) sorts pairs into Identity Narrative (life story and career,
61.3% of its pairs), Motivations and Values (27.7%), Psychological Traits (7.2%) and Social Identity (3.8%). We keep
records that state an evaluation of a target, which corresponds to Motivations and Values plus evaluative sentences
inside narratives. Operational test: the record is belief-bearing if it asserts an evaluative proposition about a
target that another informed person could reasonably reject as a matter of opinion. A fact about the speaker's own
past is narrative. Traits go to feature family 7 (plan C5), not to items.

- Belief (`new-again-ben-affleck:q:43`). Acting credentials confer no public authority (E05.4).
- Excluded narrative (`new-again-ben-affleck:q:53`). He jokes about alternative uses for tuition money.
- Embedded evaluation (`fresh:q:72`). He recalls a teacher and an empowering improvisation exercise.
  Keep the personal context. Do not infer a general rule about improvisation (plan C4).

Expect the share to be small. Only 27.7% of InterviewSim's pairs were Motivations and Values.

### 2.4 Target and stance

**R8 Target.** Stance is measured toward the target of the question (SemEval-2016 Task 6, Mohammad et al.; notes.md
[2]). Evaluations of other targets in the same answer become separate records with their own target and topic code,
and `off_target = true` for the question item. At `p2:q:156`, he takes pride in Red Sox fandom (S01, +)
but criticizes Boston's climate and appearance (S02, −). The latter is off target.
At `new-again-ben-affleck:q:69`, he criticizes pretense and values honesty (audit row 20).
Specify the target before assigning a sign.

**R9 Mode.** This extends C4's mode field. Only `own` records with a recoverable sign become labels.

| Mode | Definition and source | Rule | Example from training |
|---|---|---|---|
| own | The speaker's present view, factual and certain (FactBank CT+/CT−, Saurí and Pustejovsky 2009) | label | `p2:q:34` Praises Gibson as a director. |
| reported | Content attributed to another source by a cue (PARC 3.0 source, cue and content; Pareti 2016) | no label unless the speaker explicitly endorses it | `rose1223:q:80` Repeats a critic’s pun without endorsement (audit 13). |
| voiced | The speaker performs another party's voice, real or hypothetical | no label; look for the speaker's own stance nearby | `broadcast-fresh-20130115:q:74` Reenacts a colleague asking about casting. |
| past_self | A view attributed to the speaker's earlier self | the final position in the same turn is the label; the past view is kept as a dated note only if a date is given | `rose1223:q:6` Initial skepticism gives way to approval (audit 1). |
| hypothetical | Non-factual events (FactBank PS, U or counterfactual) | no label for the hypothetical event. A counterfactual wish labels the status quo, with the opposite sign, only if the contrast is explicit | `fresh:q:53` Prefers earlier press protections. `p3:q:175` Criticizes the hypothetical question itself. |
| irony | SemEval-2018 Task 3 (Van Hee et al.): verbal irony by polarity contrast, other verbal irony, situational irony | Polarity contrast: invert the sign only if the intended evaluation is recoverable in the same or the adjacent turn; otherwise abstain. Other verbal irony: abstain. Situational irony is a description, not a stance. | `p93:q:123` Mocks a ticket-sales allegation (E05.2, negative or abstain). `p2:q:159` Jokes about divine sporting preferences (abstain). |
| joke | Humour with no recoverable evaluation | abstain | `p10:q:157` Makes a teasing remark about flattery. |

**R10 Comparisons and similes.** Annotate `comparison_roles` (topic, vehicle, property, event, comparator; Hanks
2012 via Niculae and Danescu-Niculescu-Mizil 2014). Code the topic of the record and take the stance target from the
comparison's topic (tenor). Take the sign from the property as applied to the topic. For a literal comparison of two real
targets, create separate records only if both targets receive evaluations. At `p93:q:129`, the speaker compares
the Shah with Mubarak.

- `rose29640:q:156` Director and cinematographer must collaborate. Code their professional relationship E04.2.
  The analogy to personal relationships does not warrant X02 (audit row 49).
- `p2:q:156` The host likens fandom to suffering. Use S01 for fandom and keep the analogy as a framing feature.


**R11 Evidence.** Every quote is string-matched back to the source, as questions.py `align` already does
(SAFEPASSAGE, plan C4). Records whose sign comes from `irony` inversion or a `hypothetical` counterfactual get
`explicit_or_inferred = inferred`.

## 3. Retest ceiling: near-repeats in our data

### 3.1 How many exist

Method (run for this note; scripts in a scratch directory, not committed): I grouped the 34 training episodes into
press tours by film and date. Each transcript was cut into 40-word windows (stride 20) and embedded with bge-small.
For each pair of episodes in the same tour I kept mutual best matches at cosine ≥ 0.75, above the 0.73 99th
percentile of matches between different tours, and read every match. This counts repeated talking points, which is a
lower bound on repeated questions: captions have no question marks, and short clips miss repeats.

| Tour (training) | Episodes and dates | Repeated talking points | Belief-bearing, not excluded |
|---|---|---|---|
| DNC week 2004 | p3 07-27, p90 07-28, p10 07-29 | 8: Bush's decency and patriotism, the tax cut for the wealthiest, the WMD rationale, Kerry's character, party identity, body armor for soldiers, open debate at conventions, a courtesy line | 7 (A01.1, P01.107, P16.1619, A01.1, A02, P16.1619, A04) |
| Argo 2012 | Interview Mag 10-10, press conference 10-19, HeyUGuys 11-02, Face the Nation 12-23 | 4: John Chambers, the story is true, Shah/Mubarak and the unintended consequences of revolution, a movie that can't be exploited politically | 4 (E02.5, E01.4, P19.1921, E01.2) |
| Congo advocacy, across years | p93 2012-12, testimony 2013-07, award 2015-01, C-SPAN 2015-03 | 3: diplomatic leverage rather than tax dollars, crisis statistics, Congolese resilience | 2 (P19.1901, S03); the statistics are factual |
| The Way Back 2020 | ET 02-22, Nightline 02-22, E! 03-02, Mosaic 03-04, Kimmel 03-04, Cineplex 03-05, Extra Butter 03-06, MovieReport 11-22 | 11: more connected as an actor, Gavin O'Connor the right director, the School Ties memory, Star Wars is real to his son, Kylo Ren presents, the film is about hope, close to his own life, the young players' dedication, distraction by box office and press, relationship qualities, divorce | 5 (E02.2, E02.3, E01.2, E04.2, E05.1); 4 are X codes and 2 are narrative |
| Tender Bar 2021-22 | Kimmel 12-16, EW 2022-01-13 | 1: crying in the car scene | 0 (narrative) |
| Air 2023 | Kimmel 03-29, Critqal 04-05, Geeks of Color 04-09 | 3: Jordan talking about his mother, a film about the mother rather than Jordan, elusive genius | 2 (E01.2) |
| Batman v Superman 2016, Live by Night, Justice League 2017 | 2-3 short clips each | 0 at this threshold | 0 |

Estimate: about 30 repeated talking points in training, of which about 20 are belief-bearing and not excluded. They
cover about 45 item-episode answers. The labels we already have touch only a few of them. Among t1 records, only 11
cross-episode pairs within a tour reach quote cosine ≥ 0.70, nearly all in the DNC week, and 10 of the 11 agree in
sign. At topic level, record pairs in the same tour, topic and different episodes agree in sign 126 of 219 times
(57.5%). That is topic agreement, not item agreement, and it matches the design review's finding that topic is a weak
unit.

Held-out (metadata only): 9 of the 10 held-out episodes fall in three tight tours. The Accountant 2 (GQ 2025-04-17,
Theo Von 04-24, Kimmel 04-24), The Rip (Kimmel 2026-01-06, All the Smoke 01-14, Rogan p41 01-16) and Animals (Kimmel
2026-09-25, Bloomberg Screentime p30 10-02, Letterboxd 10-06). So held-out errors are correlated within tours. The
bootstrap must resample tours, not episodes, and a within-held-out ceiling can be computed after scoring.

### 3.2 Ceiling definition

- Pairs: the same canonical item (SAME_ITEM link), mode `own`, in two different episodes of the same tour no more
  than 60 days apart.
- Ceiling = the share of such pairs whose signs agree. Also report Cohen's κ against the sign marginals, because the
  positive base rate is high. Intervals come from a cluster bootstrap over tours.
- Precision we can expect: with about 20 items and agreement near 0.9 (10 of 11 above), the 95% Wilson interval is
  roughly 0.70 to 0.97 even before clustering. Treat the ceiling as a range, not a number. To grow n, run targeted
  extraction around the matched talking points, and add the caption tours once attribution is verified (R2).
- Same item in different years is not a ceiling. It measures belief change plus noise and feeds C8. Example: the
  Congo leverage item, 2012 vs 2015.
- Reference points: the GSS two-week retest in Park et al. 2024 (notes.md [5]) and the wave-4 repeats in Twin-2K-500
  (notes.md [6]). Response instability is expected even for real attitudes (Zaller and Feldman 1992, AJPS).

## 4. Corroboration grades and medium house effects

### 4.1 Independence

- One appearance is one source. Re-uploads and syndicated clips are detected by 5-gram shingle Jaccard ≥ 0.5 against
  earlier transcripts and folded into the original, following copy detection in truth discovery (Dong, Berti-Equille
  and Srivastava 2009, VLDB; plan C11).
- A press day (same tour, same date, short-form junket outlets) is one independence cluster. In the training data,
  ET and Nightline both aired on 2020-02-22, and Mosaic and Kimmel both on 2020-03-04. Different press days in the
  same tour are separate sources but share a tour random effect (§4.3).

### 4.2 Grades per (item, period window of 12 months)

| Grade | Rule |
|---|---|
| A | At least two independent sources agree in sign. At least one is long-form (TSP-3 and at least 20 minutes) or self-authored or testimony (TSP-4). Attribution is verified (publisher labels, or diarization plus voice match). Mode is `own` and the quotes are string-verified. |
| B | One long-form or self-authored source with verified attribution, or at least two short-form sources from different press days that agree. |
| C | Short-form from one press day only, captions with unverified attribution, the host's paraphrase ("Ben has said that 'Jersey Girl' is a film you're proud of", p2 q:8), or a sign that is only `inferred`. |
| contested | Independent sources in the window disagree in sign. Both are kept (plan §5; MADAM-RAG in C11). Excluded from headline accuracy, included in calibration and in the ceiling analysis. |

Headline scores use A and B (plan §5). Under today's data the DNC-week items (p3 and p90 are long-form or near
long-form political interviews with publisher labels) can reach A. Most 2020-23 caption items are C until R2 is done.

### 4.3 Medium house effects

Medium classes for the training episodes, with sign counts from t1:

| Medium | Episodes | Records | Negative share | Years |
|---|---|---|---|---|
| Political news and panels (CNN, Fox, Face the Nation) | 4 | 66 | 36.4% | 2004-2012 |
| Print Q&A (Interview Magazine) | 2 | 34 | 44.1% | 2012-2014 |
| Long-form conversation (Charlie Rose, Fresh Air, Larry King, NYT, podcasts) | 8 | 197 | 21.3% | 2002-2022 |
| Speech and testimony (TSP-4) | 4 | 28 | 10.7% | 2015-2016 |
| Junket and short promo | 13 | 20 | 10.0% | 2008-2023 |
| Late night | 3 | 4 | 25.0% | 2017-2023 |

These shares mix medium with era and topic: political news is all from 2004-12, when the negative share was highest
(design review, finding 6). So they are not house effects yet. The model that separates them is the state-space form
from poll pooling (Jackman 2005, Australian Journal of Political Science 40(4)), where each poll is a noisy reading of
a latent state plus a house effect:

  logit P(neg)_r = α_period(r) + δ_medium(r) + u_tour(r) + v_episode(r) + β·x_question(r)

- α is a random walk over years (Martin and Quinn 2002; notes.md [8]).
- δ is the medium house effect, sum-to-zero with a half-normal prior on its scale.
- u and v are tour and episode random effects (Wordshoal-style context effects, notes.md [10]).
- x holds question-only features (§2.2 R4 and the topic code).

Identification comes from press tours. Within one tour, the period and the items are held fixed while the medium
varies. The Way Back tour alone covers junket (ET, Cineplex, Extra Butter), news feature (Nightline), red carpet (E!),
late night (Kimmel) and long-form (Mosaic, MovieReport) within about two weeks. Report δ with intervals. If a
medium's interval spans zero, pool it. The held-out tours are mostly Kimmel and long-form podcasts, so δ_late-night and
δ_long-form are the effects that matter for transfer.

## 5. Ranked implementation plan

Ordered by expected effect on label validity per unit of work. No step touches held-out content before the
pre-registration.

| Rank | Owner | Work | Done when |
|---|---|---|---|
| 1 | @dp-data | Typed-placeholder masking (R3) and context resolution of follow-ups (R5) for the 119 host questions. Re-tag with the v3 bank enum (83 codes, parent fallback, no "other"). | N02 ≤ 5%. "support [POLITICIAN_1]" style questions get A codes. The pilot of 60 is agent-graded at parent ≥ 0.90 and leaf ≥ 0.75 (topic_bank.md gates). |
| 2 | @dp-content | Question features from R4 (preface, negative interrogative, hostile presupposition, follow-up, compound) and the v3 topic code as question-only features, replacing the v2 tag set where they overlap. | Features are computed from masked question text only. The leakage placebo (notes.md rank 2) passes. |
| 3 | @dp-data | Pairing v2: TSP class per episode (R1), question units and chains (R4, R5), CLARITY relation (R6), belief class (R7), target and off_target (R8), mode (R9), comparison roles (R10). Re-extract the 195 paired records and the 351 records. Haiku after an agent-graded pilot. | A 50-row human audit, stratified random with known probabilities, reaches 45 of 50 on speaker, quote, topic and sign, with mode errors counted separately. |
| 4 | @dp-content | Canonical item linking (§1.3): bank items with the GSS/ANES/Pew anchors from §1.2, mined items in both framings, retrieval plus verifier, τ_hi and τ_lo set on the pilot. | Auto-accept precision ≥ 0.95 (Wilson lower bound ≥ 0.90) on the pilot. Every new item's wording is human-checked. Train and test items are mined separately. |
| 5 | @dp-tab | Evaluation: retest ceiling (§3.2) on training tours. Grades A/B/C/contested (§4.2). Tour-cluster bootstrap. Results split by seen and unseen item (notes.md [12]). B0 from population priors where an item has a same_item anchor; otherwise the subject's base rate. | The ceiling is reported with an interval before any held-out score. Headline uses A and B only. |
| 6 | @dp-tab | Hierarchical P(neg) with medium house effects and topic shrinkage from parent to leaf (§4.3). It replaces the decayed base rate only if it beats it under nested CV (design review). | δ_medium is estimated with intervals. Selection follows the 1-SE rule on the outer nested score. |
| 7 | @dp-data | Caption attribution (R2): diarization plus voice enrolment from C-SPAN. Blocked on the plan C1 decision about downloading YouTube audio. | 3 caption episodes are hand-validated, and caption records lift from C to B or A. |

Agent reports for each step: head commit, what was proven and how (pilot grades, audit counts), open gaps.

## Sources

Codebooks and items (local copies in research/codebooks/):

- Policy Agendas Project, Topics Codebook (2019 update; Jones, Baumgartner et al. 2023 citation):
  minio.la.utexas.edu/compagendas/codebookfiles/Codebook_PAP_2019.pdf, local cap_us_pap_codebook_2019.pdf. CAP
  Master Codebook page: comparativeagendas.net/pages/master-codebook (it timed out when fetched; Culture 23 per a
  search summary of that page).
- IPTC Media Topics, en-GB JSON: cv.iptc.org/newscodes/mediatopic, local iptc_mediatopic_en-GB.json.
- AMPAS 98th Academy Awards Rules: oscars.org/sites/oscars/files/2025-04/98th_aa_complete_rules.pdf, local
  ampas_98th_rules.pdf.
- O*NET 27-2011.00 Actors: onetonline.org/link/summary/27-2011.00.
- GSS 2002 codebook: web.pdx.edu/~stipakb/download/Data/gss2002codebook.html, local gss_2002_codebook.html. MARHOMO
  wording: Rosenfeld 2017, Socius, doi:10.1177/2378023117727658.
- ANES 2020 questionnaire: electionstudies.org/wp-content/uploads/2021/07/anes_timeseries_2020_questionnaire_20210719.pdf.
  ANES 2004 Iraq "worth the cost" wording, as quoted in Berinsky, In Time of War, online appendix
  (press.uchicago.edu/sites/berinsky/berinsky_appendix.html).
- Pew Research Center, Beyond Distrust (2015-11-23), Q.B4: local pew_2015_beyond_distrust_topline.pdf.

Methods:

- InterviewSim, arXiv 2602.20294 (four categories and shares, §3).
- Public Discourse Corpus, arXiv 2609.20232 (TSP taxonomy, κ, attribution pipeline).
- Mixture-of-Minds, arXiv 2608.06115 §3.2 (mined questions, 90% agree skew, both framings, split mining).
- Thomas et al. 2024, arXiv 2409.13879 (CLARITY taxonomy). SemEval-2026 Task 6, arXiv 2603.14027 (agreement figures).
- Bull and Mayer 1993, Political Psychology 14(4):651-666. Typology summary:
  cribb.coventry.domains/political-discourse/bulls-typology-of-equivocation-part-1/.
- Clayman and Heritage 2002, Journal of Communication 52(4):749-775. Clayman, "Questions in Broadcast Journalism":
  clayman.scholar.ss.ucla.edu/wp-content/uploads/sites/15/2019/07/JOURNALISTIC-QUESTIONING.pdf.
- Mohammad et al. 2016, SemEval-2016 Task 6 (notes.md [2]).
- Van Hee, Lefever and Hoste 2018, SemEval-2018 Task 3, aclanthology.org/S18-1005 (irony categories, §3).
- Pareti 2016, PARC 3.0, aclanthology.org/L16-1619.
- Saurí and Pustejovsky 2009, FactBank, Language Resources and Evaluation 43(3):227-268.
- Niculae and Danescu-Niculescu-Mizil 2014, "Brighter than Gold", EMNLP, aclanthology.org/D14-1215 (§3.1, comparison
  roles after Hanks 2012).
- Jackman 2005, "Pooling the polls over an election campaign", Australian Journal of Political Science 40(4):499-517.
- Dong, Berti-Equille and Srivastava 2009, "Integrating conflicting data: the role of source dependence", VLDB.
- Zaller and Feldman 1992, "A simple theory of the survey response", American Journal of Political Science 36(3).
- Martin and Quinn 2002; Lauderdale and Herzog 2016; Park et al. 2024; Toubia et al. 2025; Egami et al. 2023;
  Gilardi et al. 2023; Aiyappa et al. 2023: see notes.md.
