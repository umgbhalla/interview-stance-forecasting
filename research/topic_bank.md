# Topic bank v3: rationale

2026-12-12. Design note for decode-predict. Companion files: [topic_bank.csv](topic_bank.csv) (83 codes) and
[qa_pairing_spec.md](qa_pairing_spec.md) (canonical items, pairing rules, retest ceiling, implementation order).
Codebook files downloaded for this note are in [codebooks/](codebooks/).

## Why replace v2

v2 (configs/ben-affleck.yaml, `taxonomy_version: 2`, 30 topics plus "other") was written by hand from the data.
The audit (audit/audit-4552-reviewed-readable.csv) passed 40 of 50 rows. Six of the ten failures were topic errors,
and all six fall into three kinds:

| Failure kind | Audit rows | What a codebook does about it |
|---|---|---|
| The free "other" bucket | 3 (accepted only "because the taxonomy has no fashion/culture bucket"), 34 | A closed bank with a parent-level fallback (CAP's NN00 "general" convention), plus explicit codes for non-substantive turns (N01) and excluded domains (X01-X03). |
| A word read literally instead of its referent | 19 (same-sex marriage filed as personal Marriage), 42 (poker players filed as actor talent), 49 (workplace analogy filed as Marriage) | Code the target of the evaluation. For a comparison, code its topic (tenor), never its vehicle (Hanks 2012, as used by Niculae and Danescu-Niculescu-Mizil 2014). |
| Cross-domain cases | 39 (courts and police in eastern Congo filed as National security), 47 (cutting a long book filed as genre merit) | CAP general guideline 5 assigns foreign-country statements to Foreign Affairs subtopics, and guideline 3 keeps homeland security (CAP 1615) for threats to the US. |

Two more problems show up in the 119 host questions (data/raw/ben-affleck/host_records.parquet, hyperion lane
01a269f5-c2e9):

- 39 of 119 questions (33%) were tagged "other", and 24 of those 39 have target "unspecified". 26 of the 39 are
  eight words or fewer. Elliptical follow-ups such as `p2:q:106` (candidacy), `rose5394:q:154` (clarification)
  and `p2:q:246` (choice) need the preceding turn.
- Generic masking lost both Kerry as a potential endorsement (`p2:q:110`) and Bush as a personal target
  (`p90:q:41`). See qa_pairing_spec.md §2.1 for subject and host masks and typed placeholders for others.

The design review (runs/design-review-20261212.md, finding 1) found topic plus date carry almost no signal for
P(neg) (AUC about 0.55). A better bank will not change that by itself. Its job is to make items comparable across
years (plan §3), give a parent level for shrinkage (notes.md [3], VAST generalized topics), and attach population
priors where a survey item exists (plan C6).

## Structure

Two levels, closed. Each record gets exactly one primary code. The code is either a leaf or, when no leaf fits, its
parent. There is no free "other".

| Layer | Codes | Source of the categories | Why this source |
|---|---|---|---|
| P Policy | 21 CAP major topics as parents, 15 CAP subtopics as leaves | Comparative Agendas Project. The US Policy Agendas codebook (2019 update, 20 major topics and 220 subtopics, [codebooks/cap_us_pap_codebook_2019.pdf](codebooks/cap_us_pap_codebook_2019.pdf) p.2) plus major topic 23 Culture from the CAP Master Codebook (comparativeagendas.net/pages/master-codebook; I could not load that page, which timed out twice, so the Culture claim rests on a search summary of it and on the US codebook's note that 609 is converted in CAP, p.22). | It is the standard closed policy taxonomy. Every subtopic has an inclusion rule and examples (2019 update, p.2), and it has explicit tie-break guidelines (p.3-5). PAP trains coders to about 95% agreement on major topics and 75% on subtopics (p.2), which gives a reliability target we can reuse. |
| A Political actors and orientations | 6 parents, 3 leaves | ANES (feeling thermometers, candidate traits, approval, participation; 2020 questionnaire) and GSS (PARTYID, POLVIEWS, the CON* confidence battery; [codebooks/gss_2002_codebook.html](codebooks/gss_2002_codebook.html)) | CAP codes policy content only. It has no code for a judgement of Kerry's warmth or for the subject's own party loyalty, which make up much of the
2004 material. The survey item banks measure exactly these objects. |
| E Entertainment industry | 5 parents, 21 leaves | IPTC Media Topics for the domain boundaries (cinema, series, film industry, celebrity, award and prize, mass media; [codebooks/iptc_mediatopic_en-GB.json](codebooks/iptc_mediatopic_en-GB.json), 1,394 terms), AMPAS Rule One for the crafts ([codebooks/ampas_98th_rules.pdf](codebooks/ampas_98th_rules.pdf)), O*NET 27-2011.00 Actors for career and work activities | No survey or policy codebook covers craft and career, which dominate actor interviews. IPTC is the news industry's controlled vocabulary for classifying exactly this kind of entertainment coverage, but it stops at "cinema" and "celebrity". The Academy's award categories are the industry's own closed list of filmmaking crafts (acting, casting, cinematography, costume design, directing, film editing, makeup and hairstyling, music, production design, sound, visual effects, writing). O*NET lists what actors actually do (auditions, interpreting roles, working with directors, ensemble work). |
| S Society and leisure | 7 parents | IPTC Media Topics (sport, communities, values, lifestyle and leisure, fashion, religion, culture) | Covers the residual human-interest content with published definitions instead of an "other" bucket. |
| X Excluded | 3 parents | plan.md Phase 1 §1 (health, recovery, family and private relationships are excluded); IPTC addiction, marriage, family, parenting definitions | These are coded so they can be dropped deliberately and counted, not lost in "other". |
| N Non-substantive | 2 parents | InterviewSim's filtering of non-answer material (arXiv 2602.20294) and a project rule | N01 is interview management. N02 is a status for unresolved references, capped at 5%. |

Each topic_bank.csv row supplies a definition, inclusion and exclusion rules, an example and a source code.
TRAIN examples use question or stance IDs and short paraphrases. Some rows use codebook examples or record the absence of an example.

## Coding rules

1. **Code the target of the evaluation.** This is CAP general guideline 1 ("the single predominant, substantive policy
   area rather than the targets of particular policies or the policy instrument", p.3), extended to all layers. The
   setting, the speaker's job and comparisons do not decide the code.
2. **Choosing a layer.** The type of the target decides: a policy goes to P, a politician, party, ideology or
   institution to A, a work, craft, the industry, a career or fame to E, a private person's health, family or
   relationships to X, and anything else to S. One target can be seen two ways (the Argo rescue is both history in a
   film and a military operation). In that case the question's framing decides, and the other code goes in an
   optional `secondary_code` field that is never used as a label.
3. **Parent fallback.** If no leaf fits, code the parent. This is CAP's NN00/NN99 convention (p.4 guideline 6).
4. **Ties inside P** go to the numerically lower code (CAP guideline 7, p.4).
5. **Foreign countries.** Follow CAP guideline 5 (p.4-5). Statements about another country's institutions or
   politics go to P19.1921, human rights to P19.1925, aid to P19.1901, and UN peacekeeping to P16.1602 (CAP lists it
   there, p.43). P16.1615 is only for threats to the US homeland (guideline 3).
6. **Comparisons and similes.** A comparison has a topic (tenor), a vehicle, a shared property, an event and a
   comparator (Hanks 2012, as summarised in Niculae and Danescu-Niculescu-Mizil 2014, §3.1). Code the topic.
   At `rose29640:q:156`, a personal analogy describes professional collaboration (E04.2).
   At `ben-affleck:q:18`, a comparison to Brando praises makeup artistry (E02.5).
7. **Question code and record code are separate.** The question is coded from its resolved text. Each answer record
   is coded from its own target. When they differ, as in deflection, both codes are kept, and `off_target = true`
   becomes a feature (qa_pairing_spec.md §2.4).
8. **Excluded and sensitive.** X codes are assigned, then those records are dropped from items and features. S06
   religion is coded but needs review before any item uses it (GDPR Art. 9, plan §6).

## Mapping v2 to v3

Counts are v2 Haiku topics on the 351 training records (t1.parquet, lane 01a269f5-c2e9). "Split" means the v3 code
depends on the record's target type under rule 2. The tagger re-codes these; there is no mechanical relabel.

| v2 topic | Records | v3 code(s) | Split rule |
|---|---|---|---|
| Political leadership and candidates | 31 | A01.1 / A01.2 / A01.3 / A05 | character vs record vs prospects; the subject's own candidacy is A05 |
| Quality of a film or show overall | 30 | E01.1 | a judgement of only the script or a performance moves to E02.x |
| Character and integrity of individuals | 27 | S03 / A01.1 / E04.2 | private person vs politician vs colleague at work |
| other | 26 | re-coded, none kept | rules 1-6; elliptical questions resolved from context (spec §2.2) |
| International aid and human rights | 21 | P19.1901 / P19.1905 / P19.1921 / P19.1925 / P19.1926 | CAP guideline 5 |
| Talent or performance of an actor | 20 | E02.1 | non-actors (poker players) leave E |
| Acting as a craft and career | 19 | E02.2 / E04.1 | technique vs career choice |
| Directing and production techniques | 18 | E02.3 / E02.5 / E03.2 | directing vs other crafts vs exhibition formats |
| Artistic merit of a genre or story theme | 14 | E01.2 | adaptation choices go to E02.4 |
| Appeal or complexity of fictional characters | 13 | E01.3 | |
| War and military intervention | 11 | P16.1619 / P16.1602 / A06 | the war vs peacekeeping vs the military as an institution |
| Fame and public attention | 11 | E05.1 | |
| Writing and adapting stories | 10 | E02.4 | |
| Skill of directors and other filmmakers | 9 | E02.3 / E02.5 | |
| Career opportunities and creative ambition | 8 | E04.1 | |
| Civility in political debate | 8 | A04 | |
| Quality and fairness of media coverage | 8 | E05.2 / A06 / E05.3 | coverage of celebrities vs the press as an institution vs film critics |
| Creative collaboration and trust on set | 7 | E04.2 | |
| Marriage and romantic relationships | 6 | X02 / P02.202 / E04.2 | own relationships vs policy vs simile (rule 6) |
| Party loyalty and partisanship | 6 | A02 / A03 | |
| Sports and fan culture | 6 | S01 | |
| Community and local development | 6 | S02 / P14 | a place vs urban policy |
| Personal growth and coping with setbacks | 6 | S03 / X01 | recovery and health are excluded |
| Fair pay and economic opportunity | 5 | E03.4 / P05 / P01 | entertainment pay vs labour policy vs the economy |
| Studio economics and commercial pressures | 5 | E03.1 | |
| Parenting and family life | 5 | X03 / E04.2 | a child actor as a colleague is E04.2 (p2: "We had a wonderful experience with her.") |
| Value of reviews and criticism | 4 | E05.3 | |
| Friendship and mutual support | 4 | S03 / X02 / E04.2 | norms of friendship vs private friendships vs colleagues |
| Public spending and taxation | 3 | P01.107 / P01.105 / P06 | |
| National security and intelligence | 3 | P16.1603 / P16.1615 / P19.1921 | CAP guidelines 3 and 5 |
| Value of historical accuracy and research | 1 | E01.4 | |

Every v2 political and policy topic now has a published anchor (a CAP subtopic or an ANES/GSS battery). The
entertainment and personal topics are re-based on IPTC, AMPAS and O*NET definitions instead of descriptions written by
hand.

## Reliability gates for the tagger

The PAP agreement levels for trained coders (about 95% on major topics and 75% on subtopics, codebook p.2) become the
gates:

- Pilot (agent-graded, about 60 questions and 60 records stratified by episode and medium): parent accuracy at
  least 0.90 and leaf accuracy at least 0.75. N02 on at most 5% of questions. No belief-bearing record coded X or N.
- After Haiku runs at scale: the 50-row human audit, drawn by stratified random sampling with known inclusion
  probabilities (notes.md [19]), must meet the same thresholds.
- Haiku vs Sonnet agreement is reported but is not a gate. Agreement between two correlated models is not accuracy
  (notes.md [18]).

## Limits

- The A layer's parent and leaf list was designed here from the ANES and GSS batteries. It is not a published
  two-level codebook.
- E and S have no human reliability study for interview speech. Their gates rest on our own audit.
- AMPAS categories describe awards, not opinions. They give the closed list of crafts and nothing else.
- I did not fetch the CAP Master Codebook page itself (it timed out twice). The P layer uses US PAP codes, which the
  2014 update aligned with CAP (codebook p.2), plus CAP 23 Culture.
