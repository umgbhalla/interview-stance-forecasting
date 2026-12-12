<!-- Source: https://claude.ai/artifact/Y9FVwdCeXVxpUuMvbpzk4U (rev 24), exported 2026-12-12 -->


# Research plan: a pipeline to decode and predict people
2026-12-11 · Umang Bhalla

## Summary
The goal is a pipeline that reads what a named person has said in public (blogs, interviews, podcast transcripts, and optionally face, voice and psychological observation), turns it into dated, structured records with evidence, mines questions and answers from them, holds some answers back, predicts them, and tracks how the person's positions move over time. A simple non-LLM twin is built first, and every LLM twin is scored against it on the same held-out questions.
Phase 1 (decided Dec 11, 2026). The first cohort is five or six named people with long, dated public records, with Ben Affleck as the planned first subject. Nothing has been collected on him yet. The closest prior work is InterviewSim (1,000 public figures, 671K interview Q&A pairs, no data released). Legislators and justices come in phase 2 and consented volunteers in phase 3.
What the search found, in short:

- Nobody has built the whole thing. The closest partial systems are the [Digital Twin of the US Congress](https://arxiv.org/html/2505.00006) (public figures, split by date, party-line baseline), [European Parliament voting personas](https://arxiv.org/pdf/2506.11798) (votes after the model's cutoff), [Mixture-of-Minds](https://arxiv.org/pdf/2608.06115) (questions mined from public text, newest 20% held out) and [SPIRIT](https://www.alphaxiv.org/abs/2603.27056) (public posts linked to the same people's survey answers). Commercial twins (Delphi.ai, Simile, Aaru) publish no held-out per-person test.

- Each part has strong prior work on its own. The open problems sit at the joins: knowing who is actually speaking, keeping verbatim evidence for each extracted stance, choosing held-out questions that are fair, telling real belief change apart from noise or a change of medium, and corroborating one answer across sources that quote each other.

- Simple baselines are hard to beat. Persistence (the person's last stance), the camp or party line, nearest past answers and random forests match or beat LLM twins on individual answers in several studies. So the non-LLM twin is the bar, not a formality.

- Text is the validated signal. Text predicts self-reported traits at about r = .29 to .34. No study shows face, voice or physiology adding held-out accuracy over a person's own text, and the EU AI Act has banned inferring political views from biometrics since 2 February 2025.

- Leakage is the biggest threat for public figures. An LLM may already know what a famous person said later. Test answers must come after the model's training cutoff plus a buffer, with a name-only control.
How to read the parts below: each component says what it does, its inputs and outputs, what papers show (with links), what is still open, and where it sits in the build order. Lines marked My synthesis are my own inference, not a tested result. The research notes behind this plan, with every source and how closely it was read, are in /mnt/project-files/research/decode-predict/_research/ (files A, B and C). Nothing here is legal advice.

## Contents

- [Summary](#summary)

- [System at a glance](#system-at-a-glance)

- [Has this been done end to end?](#has-this-been-done-end-to-end)

- [Phase 1: named interviewees, Ben Affleck first](#mvf8q293agr.50028)

- [C1 Sources, consent and licensing](#c1-sources-consent-and-licensing)

- [C2 Ingestion](#c2-ingestion-audio-and-text-to-timed-transcripts)

- [C3 Person resolution](#c3-person-resolution-who-is-speaking-or-writing)

- [C4 Structured extraction](#c4-structured-extraction-claims-stances-and-evidence)

- [C5 Feature schema](#c5-feature-schema-built-bottom-up)

- [C6 Question and answer generation](#c6-question-and-answer-generation)

- [C7 Holdout and time split](#c7-holdout-leakage-and-the-time-split)

- [C8 Belief change over time](#c8-belief-change-and-the-person-vector-over-time)

- [C9 The first non-LLM twin](#c9-the-first-non-llm-twin)

- [C10 LLM twins and harness](#c10-llm-twins-and-the-comparison-harness)

- [C11 Evaluation and corroboration](#c11-evaluation-corroboration-and-weighing-on-proof)

- [C12 Face, voice and psych](#c12-face-voice-and-psych-observation)

- [Build order](#build-order)

- [Open problems and gap list](#open-problems-and-gap-list)

- [Proposed free checks](#proposed-free-checks-and-next-steps)

- [Sources](#sources)

## System at a glance

[figure: component map · 12 parts, one shared test set]
Read it from the top. Public material becomes dated records with evidence (C1 to C4), which give a feature table and question-answer pairs (C5, C6). C7 splits them by time, so every model trains before a cut date and is tested after it. The trajectory model (C8), the non-LLM twin (C9) and the LLM twins (C10) all predict the same held-out answers, and C11 scores them. Face and voice (C12, dashed) join only if they beat text alone.

## Has this been done end to end?
No published system covers all of it: public multi-source material about named people, structured beliefs with evidence, mined questions with a time-based holdout, trajectory tracking, and a non-LLM baseline. Each system below covers a slice.

|System
 |Built from
 |Held-out test
 |Time
 |Non-LLM baseline
 |
|[Park et al. 1,052-person agents](https://arxiv.org/abs/2411.10109)
 |2-hour private interviews
 |GSS, Big Five, games, normalised by 2-week retest
 |retest only
 |demographic prompt only
 |
|[Twin-2K-500](https://arxiv.org/html/2505.17479v1)
 |500 survey answers
 |4 waves
 |1 to 2 week gaps
 |random
 |
|[Funhouse Mirrors](https://arxiv.org/html/2509.19088v4)
 |Twin-2K personas
 |19 preregistered studies
 |no
 |XGBoost
 |
|[HugAgent](https://arxiv.org/html/2510.15144v3)
 |questionnaire and chat
 |cross-domain, cross-person
 |within session
 |no
 |
|[Individual Turing Test](https://arxiv.org/html/2603.01289v1)
 |10 years of one person's messages
 |acquaintance ranking
 |history window varied
 |no
 |
|[Dennett model](https://arxiv.org/abs/2302.01339v2)
 |a philosopher's published works
 |10 new questions, expert test
 |no
 |no
 |
|[Digital Twin of US Congress](https://arxiv.org/html/2505.00006)
 |3M+ tweets by members
 |votes after 2023-01-01
 |split by date
 |party line, majority
 |
|[EP voting personas](https://arxiv.org/pdf/2506.11798)
 |Wikipedia and attribute personas
 |2024 roll calls after model cutoff
 |cutoff-aware
 |majority, BERT
 |
|[SPIRIT](https://www.alphaxiv.org/abs/2603.27056)
 |public X and Reddit posts
 |same people's Ipsos answers
 |no
 |no
 |
|[Mixture-of-Minds](https://arxiv.org/pdf/2608.06115)
 |public text, audience clusters
 |newest 20% held out
 |split by date
 |no
 |
|[TimeChara](https://arxiv.org/html/2405.18027v1)
 |fictional characters
 |point-in-time questions
 |cutoff retrieval
 |no
 |
|[Delphi.ai](https://www.fastcompany.com/91356476/delphi-ai-digital-mind), [Simile](https://thenextweb.com/news/simile-200-million-agentic-twins-ai-market-research), [Aaru](https://semafor.com/article/11/06/2024/ai-startup-aaru-defends-using-artificial-intelligence-for-polling)
 |creator content, interviews, demographic agents
 |none published
 |not described
 |no
 |Numbers that matter for this plan:

- Park et al., current version: agents reach 72.8% on GSS items against 79.5% for the same people retaking the survey two weeks later. A gradient-boosted tree reached 72.6%. The widely quoted "85%" comes from the November 2024 version and its press coverage.

- Funhouse Mirrors: a full persona scores 0.748 against 0.734 for an empty persona, so most of the accuracy is the model's general prior, not the person.

- EP voting: BERT on speeches 0.762, LLM persona 0.793, majority 0.666. For 150 of 653 MEPs the model recalled the party group from the name alone, which is leakage.

- TimeChara: point-in-time consistency rose from 46% to 95.5% once retrieval was cut at the question's date.
My synthesis: the Congress twin and Mixture-of-Minds are the two templates to copy. The Congress twin gives named public figures, a date split and a party-line baseline. Mixture-of-Minds gives questions mined from text, separately for train and test, with both framings asked to cancel a 90% agree bias. Neither tracks a person's trajectory, and neither keeps evidence per answer.

## Phase 1: named interviewees, Ben Affleck first
Decision (Umang, Dec 11, 2026). The first cohort is named people known through interviews, podcasts and blogs. Ben Affleck is the planned first subject; nothing has been collected on him and nothing will be until Umang says so. Legislators and justices move to phase 2, and consented volunteers to phase 3.
Closest prior work. [InterviewSim](https://arxiv.org/abs/2602.20294) (Salesforce Research, 2026) is the nearest published system to this phase. It built twins of 1,000 public figures from 23,536 public interview transcripts (about 23.5 per person, mostly 2015 to 2024), with 671,424 question-answer pairs extracted by GPT-4.1. It splits each person's transcripts by time (oldest 80% to train, newest 20% to test). Interview grounding beat a Wikipedia profile, and contradictions rose by 27 to 40% for people with thin interview coverage. Only 3.8% of pairs were about social identity and 27.7% about motivations and values; most were life story. Its open-answer scores depend on the judge: the same outputs scored 3.27 with one judge and 2.21 with another. It has no non-LLM baseline, no belief trajectories, and released no data. [NewsInterview](https://convokit.cornell.edu/documentation/interview.html) offers 500 NPR and CNN two-person interviews (2000 to 2020) under CC BY 4.0, a free test bed for the question-answer step.

### 1. Picking the first handful
My synthesis. Pick five or six people who meet most of these:

- Long, dated record: ten or more years and at least 30 long-form appearances, since InterviewSim's errors rose where coverage was thin.

- Two media: interviews plus their own writing (blog, essays, posts), so medium effects can be told apart from belief change.

- Recurring topics: the same subjects come up across years, so forward test items exist.

- A documented change of view: at least one known shift, to check C8 against.

- A spread in fame: very famous people are memorised by LLMs, so include at least one less famous person as a cleaner LLM test.

- Workable sources: their own site, publisher transcripts or RSS feeds, rather than scraped video.

|Candidate
 |Why
 |Main media
 |LLM leakage risk
 |
|Ben Affleck (planned first)
 |decades of talk-show, press-tour and long-form interviews; recurring work and public topics
 |spoken; little own writing
 |very high
 |
|Matt Damon
 |many joint interviews with Affleck, a hard test for person resolution with two named speakers
 |spoken
 |very high
 |
|Paul Graham
 |dated essays on his own site since about 2001, plus talks and interviews
 |written first
 |high
 |
|Vitalik Buterin
 |dated blog posts since about 2013 and many podcasts; writes about changing his views
 |both
 |high
 |
|Tyler Cowen
 |daily blog since 2003 plus many guest appearances; co-written blog, so author tags matter
 |both
 |medium
 |
|One less famous long-form guest
 |a cleaner test of what LLMs do not already know
 |both
 |low
 |The records in this table are from general knowledge and are checked in free check 1 before anyone is chosen. For every subject, topics about health, recovery, family and private relationships are excluded: they are sensitive personal data, not the beliefs this system predicts, and the coverage is mostly second-hand.

### 2. Sources per person

|Source type
 |How to get it within terms
 |Weight as evidence (my synthesis)
 |
|Long-form podcasts
 |the publisher's RSS feed and the transcripts publishers post themselves; not Spotify or scraped YouTube
 |high: long, first-person, the person's own words
 |
|Talk shows and TV interviews
 |network-published transcripts; NewsInterview and MediaSum for older CNN and NPR material
 |medium: short answers, performance for an audience
 |
|Press-tour interviews
 |publisher pages; many near-repeats of the same questions
 |low for belief, but useful as repeats (see 4)
 |
|Print and magazine Q&A
 |the publisher's page; keep derived records and short quotes only
 |medium: edited by the outlet
 |
|Their own writing and posts
 |their own site or official platform API
 |high: self-authored, exactly dated
 |
|Third-party coverage (profiles, gossip)
 |used only to find the original appearance
 |zero: counts only once traced to a direct quote
 |
|Identifiers
 |Wikidata and the person's verified handles (C3)
 |links accounts, not beliefs
 |

### 3. Turning transcripts and posts into questions and answers
Interviews arrive already shaped as questions and answers, which is why this cohort suits the plan.

- Attribute every turn to a named speaker (C2, C3) and keep only turns where the subject actually speaks, using the Public Discourse Corpus participation filter.

- Pair each interviewer question with the subject's answer, and keep the medium, the interviewer, the audience and the date.

- Keep only belief-bearing answers. InterviewSim's split suggests most pairs will be life story, so expect a small share.

- Map each question onto a canonical item in a topic bank, so the same question asked in 2016 and 2024 counts as one item. This is what makes change over time measurable.

- Store each answer twice: as the C4 record (stance, strength, reason, evidence span) and as a closed item (stance on a five-point scale). Closed items are the headline score, because they can be scored exactly and every C9 baseline can predict them; open answers are scored by several judges and reported apart, since InterviewSim's judges disagreed by about a point on a five-point scale.

- Own writing goes through the same steps, with the blog post's own question or title as the prompt.

### 4. Holdout and time splits for this data

- Unit: the episode. All turns from one appearance stay on the same side.

- Forward split per person: several cut dates with a one to three month gap, as in C7, rather than InterviewSim's single 80/20 split.

- Leakage: for a person as famous as Ben Affleck, nearly every past interview predates current LLMs' training, so past items only test the non-LLM twins cleanly. My proposal: the honest LLM test is prospective. Freeze each twin's predictions for a set of canonical questions before a new appearance airs (for example, before a film's press tour), then score them when it does. Nothing needs collecting until Umang starts that subject.

- Ceiling: press tours ask the same questions many times within weeks. Agreement between those near-repeats is the person's own retest ceiling, the number the plan otherwise lacked for public figures.

### 5. Corroboration across sources

- A stance at time t is supported by independent episodes, not by articles. Syndicated clips, re-uploads and quotes in news stories are traced back to the original appearance and counted once.

- Each source type gets a learned reliability (Dawid-Skene, C11) per topic, starting from the weights in the table above.

- Medium effects (talk show versus long-form versus own writing) are estimated as house effects (C8), so a joke on a talk show does not read as a change of belief.

- If two appearances in the same period disagree, both are kept with their context rather than forced into one answer.

- Each held-out answer carries a grade: A for several independent long-form or self-authored sources, B for one, C for short-form or paraphrase only. Headline scores use A and B.

### 6. Licensing and consent limits for public material about named people

- Copyright, US. Interview transcripts and articles belong to their publishers. Two 2025 rulings found training on books to be fair use ([Kadrey v Meta](https://www.copyright.gov/fair-use/summaries/Kadrey-v-Meta-Platforms-Inc-788-F-Supp-3d-1028-ND-Cal-2025.pdf); [Bartz v Anthropic](https://www.whitecase.com/insight-alert/two-california-district-judges-rule-using-books-train-ai-fair-use)), but Bartz held that keeping pirated copies was not. My synthesis: store derived records and short quotes with links, never full copies, and never use copies obtained against a site's terms.

- Copyright, EU. The DSM Directive allows text and data mining for research organisations (Art 3) and otherwise only where the rights holder has not opted out (Art 4); courts are still deciding what a valid opt-out looks like ([summary of LAION and other cases](https://www.taylorwessing.com/de/interface/2025/online-and-ai-generated-content/ai-and-copyright-litigation-in-the-eu-and-the-uk)). Respect robots and terms-of-use opt-outs. UK and Indian rules were not checked here.

- Platform terms. YouTube forbids scraping and collecting faces; Spotify forbids model training and profiling (C1). RSS feeds and publisher pages each have their own terms, which free check 1 records.

- Personal data. Statements a person made public themselves are the strongest case under GDPR Art 9(2)(e) and outside India's DPDP Act; third-party reporting and inferred beliefs are weaker (C1, C12). Beliefs about religion or politics stay special-category data in the EU.

- Publicity and false statements. State digital replica laws such as Tennessee's ELVIS Act and New York's contract rules target voice and likeness ([overview](https://lawreview.vermontlaw.edu/striking-the-right-balance-state-digital-replica-laws-first-amendment-rights-and-the-path-toward-federal-regulation/)); the federal NO FAKES Act was still a proposal at that article's date. Text that predicts opinions is not clearly covered, but presenting predicted words as real statements could raise false-light or defamation claims, which this plan did not research. So: no generated voice or face, every output labelled as a prediction, and twins kept internal.

- Consent. The subjects are not contacted and have not consented. That keeps this phase to internal research: no published per-person profiles (AoIR, Pennekamp et al.) and legal advice before any product use.

### Later phases

- Phase 2, legislators and justices: speeches plus recorded votes give forced-choice answers to check twins against, and a panel for dynamic ideal points.

- Phase 3, consented volunteers: the only route to the person's own survey answers, a true retest ceiling, and any face or voice work (C12).

## C1 Sources, consent and licensing
What it does. Picks whose material is collected, from where, under which licence, and what each source can serve as: evidence for decoding, or gold answers for testing. The most useful source pairs a person's own words over time with that same person's own answers or choices, such as survey items, votes or rulings.
Inputs and outputs. In: a list of people and candidate sources. Out: a source register with, per item, the person, date, medium (spoken unscripted, spoken scripted, written by self, written possibly by staff), licence, consent basis and allowed uses.
What the sources show.

- Legislators and judges are the only large named populations with dated speech plus forced-choice answers. Ready corpora: ["You Have the Floor"](https://researchdiscovery.drexel.edu/esploro/outputs/journalArticle/You-Have-the-Floor-A-Speaker-Aligned/991022061654004721), one file per US member with speeches and roll-call votes; [Voteview](https://voteview.com/about), every roll call; [CourtListener](https://wiki.free.law/c/courtlistener/help/api/bulk-data/bulk-legal-data), judges' opinions under a Public Domain Mark; [ConvoKit Supreme Court](https://convokit.cornell.edu/documentation/supreme.html), 1.8M utterances 1955 to 2023 with each justice's vote; [ParlSpeech](https://fis.leuphana.de/en/datasets/the-parlspeech-data-set-annotated-full-text-vectors-of-39-million/), millions of speeches from several European parliaments; [TheyWorkForYou](https://www.theyworkforyou.com/api/terms), UK Hansard under the Open Parliament Licence.

- Interviews and podcasts of named people over years are scarce. The [Public Discourse Corpus](https://arxiv.org/pdf/2609.20232) has 998 interviews of 100 public figures, 2016 to 2026, research use only. [SPoRC](https://arxiv.org/html/2411.07892v2) has 1.1M podcast episodes but only May and June 2020, non-commercial. [MediaSum](https://convokit.cornell.edu/documentation/mediasum.html) spans years but is research-only. The [Spotify Podcast Dataset](https://podcastsdataset.github.io) is reported withdrawn. [YouTube-Commons](https://www.huggingface.co/datasets/PleIAs/YouTube-Commons/blob/main/README.md) has 22.7M CC-BY transcripts with dates.

- Text linked to the same person's own survey answers exists but is small and consent-limited: the [Understanding Society Twitter study](https://b2find.eudat.eu/dataset/79e85819-5652-5e72-a8f2-9f400e3239b5) (about 30% of Twitter users consented), [SPIRIT](https://www.alphaxiv.org/abs/2603.27056) on an Ipsos panel (raw posts not released), and the [ANES panel](https://electionstudies.org/data-center/2024-time-series-study/) with redacted open-ended answers across 2016, 2020 and 2024 (anonymous people, so good for validating the decoder, not for named twins).

- Datasets that pair answers with reasons: [PrimeX](https://arxiv.org/abs/2510.00174v1) has 858 US respondents with opinions, written explanations of why, and Primal World Beliefs. [PANDORA](https://arxiv.org/abs/2004.04460v2) has Reddit authors with Big Five scores for 1,608 of them. The [Spotify Million Playlist Dataset](https://aicrowd.com/challenges/spotify-million-playlist-dataset-challenge/challenge_rules) is challenge-use only, with no commercial use or redistribution.

- Platform terms close two easy routes. [YouTube's terms](https://www.youtube.com/static?template=terms) forbid scraping and collecting faces. [Spotify's developer policy](https://developer.spotify.com/policy/) forbids scraping, model training and building profiles of users, with no research exception.

- Law, from the research notes, not legal advice: GDPR Article 9 treats political and religious views as special categories, and "manifestly made public" is read narrowly. India's DPDP Act does not apply to data a person made public themselves, such as their own blog; its main duties start 13 May 2027. Full detail and sources are in file C, part 3.
The question-first versus observed-data debate. One camp asks people questions and models their answers (Park, Twin-2K-500, PrimeX). The other reads what people already did or wrote (Kosinski's Likes, SPIRIT's posts, the Congress twin's tweets). My synthesis: this pipeline needs both, in different roles. Observed public material is the evidence the twin may read; answers to questions (or votes and rulings as stand-ins) are the gold it is tested on. For people with no recorded answers, the gold has to be their own later statements, or answers they give with consent.
My synthesis. Umang picked named interviewees for phase 1, with Ben Affleck first (see Phase 1 above). For phase 2, use US legislators and Supreme Court justices: dated speech, recorded choices, and the cleanest licences. For interview-style material that is already licensed, use NewsInterview (CC BY 4.0) or the Public Discourse Corpus under its research licence. Collect podcasts only from public RSS feeds or creators' own files, and store derived text and features, not audio.
Open problems.

- No public dataset pairs a named person's interviews over years with that person's own survey answers.

- Votes are strategic and whipped, so they are imperfect stand-ins for belief.

- Licences not yet checked: ParlSpeech V2, Voteview, ConvoKit and Oyez, PANDORA, Vote Smart bulk reuse.

- Whether a twin of a named person counts as profiling, and defamation or publicity-right risk, were not researched. These need a lawyer before any product use.
Build order. Step 1. Nothing else can start until the phase 1 cohort is fixed and each source's terms are written down.

## C2 Ingestion: audio and text to timed transcripts
What it does. Turns audio and video into text with speaker turns and timestamps, and normalises blogs and written interviews into the same form. Every later evidence pointer refers back to a span here.
Inputs and outputs. In: audio, video, HTML, PDF, existing transcripts. Out: utterances with (episode, speaker cluster, start and end time, text, ASR model and version, diarization confidence), plus the episode's date and medium.
What papers show.

- ASR is mature. The [Open ASR Leaderboard](https://huggingface.co/blog/open-asr-leaderboard) puts Parakeet CTC 1.1B at 6.68 WER with very high throughput, close to Whisper large-v3 at 6.43 on long-form audio. [WhisperX](https://arxiv.org/html/2303.00747v2) adds forced alignment for word times, but word boundaries within 200 ms are found only about 60 to 65% of the time.

- Diarization (who spoke when) is the weak link. On real conversation the best open model, DiariZen, reaches about 13% diarization error and a commercial pyannote model about 11% ([benchmark](https://arxiv.org/html/2509.26177v1)). [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) is CC-BY-4.0 and has an "exclusive" mode, one speaker at a time, which makes merging with word times easier. [Streaming Sortformer](https://arxiv.org/html/2507.18446v1) is fast but capped at 4 speakers.

- The [Public Discourse Corpus](https://arxiv.org/pdf/2609.20232) shows the two failures this stage will hit: videos where the named person is not actually speaking (it adds a "target speaker participation" filter, kappa 0.62), and an attribution pipeline nobody validated.
My synthesis.

- Use Parakeet for bulk transcription, and re-run a stronger model only on spans that end up quoted as evidence. Record model and version per transcript.

- Keep evidence pointers at utterance level and treat word times as approximate.

- Wrong speaker attribution is the largest single way a wrong belief gets attached to a person. Carry a speaker-confidence field forward and drop claims from low-confidence turns.

- Copy the PDC participation filter before transcribing anything.
Open problems.

- No paper measures how diarization error turns into wrongly attributed stances downstream.

- Panels with more than 4 speakers, cross-talk and phone-quality audio.
Build order. Step 2, together with C3. First deliverable: a gold set of about 20 episodes with human-checked speaker turns, used to measure diarization error and the rate of claims attributed to the wrong person.

## C3 Person resolution: who is speaking or writing
What it does. Links each speaker cluster, byline and account to one canonical person, and links the targets of their statements (people, organisations, policies) to canonical IDs.
Inputs and outputs. In: diarized utterances, episode metadata (title, show notes), bylines, declared accounts. Out: (utterance, person ID or "unknown", which signals agreed, confidence), with person and target IDs from Wikidata.
What papers show.

- Voice: [ECAPA-TDNN](https://arxiv.org/abs/2005.07143v3) speaker embeddings are the standard way to match a cluster against clips verified as the person. [VoxCeleb2](https://ar5iv.labs.arxiv.org/html/1806.05622) shows the classic recipe for collecting such clips of public figures.

- Text: naming speakers from what is said tops out near F1 0.6, and recall is capped at 67% because a third of speakers are never named in the transcript ([Adobe, MediaSum](https://arxiv.org/html/2407.12094v1)). An [LLM pass over a whole diarized transcript](https://arxiv.org/html/2509.15082v1) cuts diarization error by about 30% on two-party clinical audio but reports no naming accuracy.

- Entities: [ReFinED](https://arxiv.org/pdf/2207.04108) links mentions to 90M+ Wikidata entities, so a stance can become (person ID, target ID, polarity, date).

- Accounts: for public figures, declared links (verified handles, Wikidata properties for X, YouTube and podcast IDs) are cheaper and more accurate than content-based matching ([review](https://arxiv.org/html/2409.08966v1)).

- Authorship by style is weak: GPT-4-class models wrongly say "same author" often, with one-to-one precision of 45.5% on Guardian articles ([AIDBench](https://arxiv.org/html/2411.13226v1)). Content-based de-anonymisation works well enough to be a privacy risk ([tournament attribution](https://arxiv.org/html/2601.12407v1)).
My synthesis.

- Link an utterance to a person only when at least two independent signals agree, for example voiceprint plus host introduction, or byline plus declared account. Leave everything else "unknown" rather than guess.

- Tag provenance on every source: spoken unscripted, spoken scripted, written by self, written possibly by staff. Op-eds and posts may be ghost-written, and no paper handles that for twins.

- Restrict the pipeline to public, self-attributed material of public figures, and never re-identify anonymous accounts.
Open problems. Nobody publishes a combined resolver (voiceprint, introductions, metadata, Wikidata) with measured precision for public figures. This is buildable and testable on the C2 gold set.
Build order. Step 2, with C2, scored on the same gold episodes.

## C4 Structured extraction: claims, stances and evidence
What it does. Reads a person's attributed utterances and writes structured records: what they claimed, which way they lean on a named target, the reason they gave, how sure they sounded, and the exact words it rests on.
Inputs and outputs. In: attributed utterances from C3. Out: one record per statement:

|Field
 |Meaning
 |
|person, target
 |canonical IDs from C3
 |
|stance
 |ordinal, for example strongly against to strongly for
 |
|claim, reason
 |the claim, and a reason only if stated nearby
 |
|strength
 |hedged, plain or emphatic
 |
|mode
 |own view, reported speech, hypothetical, devil's advocate, joke
 |
|explicit or inferred
 |stated outright, or implied
 |
|evidence
 |verbatim span, checked character offsets, episode, time
 |
|date, medium
 |when and where it was said
 |
|extractor, confidence, review status
 |which model and prompt, its confidence, human-checked or not
 |The last row reuses the record design in this channel's research database notes (/mnt/project-files/research/historic-db/04-record-schema.md), which already carry evidence, extractor, confidence and review status on every record.
What papers show.

- Factual claims extract well: [Claimify](https://arxiv.org/pdf/2502.10855) reaches 99% entailment with the source and about 88 to 92% coverage.

- LLMs mis-copy "verbatim" evidence 5 to 10% of the time even with top models ([SAFEPASSAGE](https://www.arxiv.org/pdf/2510.00276)), so every quote must be string-matched back to the source. [LangExtract](https://github.com/google/langextract) returns character offsets for this.

- Stance toward an explicit, named target is mostly solved (F1 in the 80s on standard sets), but implicit and sarcastic stance is not (VaxxStance 53.1 with GPT-4) ([stance survey](https://arxiv.org/html/2505.08464v1)).

- Argument relations are hard, and chain-of-thought "doubled subtle hallucinations" ([argument mining survey](https://arxiv.org/html/2506.16383v3)).

- Persona facts that are implied score about 20 F1 points below stated ones (39.2 against 59.2) ([persona triples](https://arxiv.org/pdf/2109.12702)).

- Positions on one axis can be scaled from text: [Wordfish](https://ideas.repec.org/a/wly/amposc/v52y2008i3p705-722.html), [text-based ideal points](https://ar5iv.labs.arxiv.org/html/2005.04232) (correlation .79 to .94 with votes), a [time-varying version](https://ar5iv.labs.arxiv.org/html/2206.10877), and [asking an LLM and averaging](https://arxiv.org/html/2311.16639v3) (r = .94 with expert placements).

- Coding free text into fixed survey categories is near human level for top LLMs: 93.9% against 94.7% for a second human, about 5 points below on the hardest items ([Mellon et al.](https://orca.cardiff.ac.uk/177688/1/mellon-et-al-2024-do-ais-know-what-the-most-important-issue-is-using-language-models-to-code-open-text-social-survey.pdf)).

- Hedging labels are noisy: LLMs agree with each other at kappa 0.53 on epistemic modality in the [Public Discourse Corpus](https://arxiv.org/pdf/2609.20232).
My synthesis.

- No published schema covers opinion statements with claim, stance, reason, strength, mode, time and evidence together. Claimify is for factual claims. The table above is my proposal and must be validated on our own gold set.

- Extract a reason only when it sits in the same local window as the claim. Never infer premises.

- Use a different model family to judge extractions than to make them.

- The "mode" field matters most for spoken material: quoting others, hypotheticals and devil's advocacy will otherwise be read as the speaker's own view.
Open problems.

- Implicit stance in long, hedged spoken answers.

- Keeping the meaning of several position axes stable across years; one axis is solved, several are not.
Build order. Step 3. Gold set of 50 records growing to 200, with the targets from the research database notes: precision at least 0.90 and recall at least 0.75 before C5 consumes the output.

## C5 Feature schema, built bottom up
What it does. Turns the C4 records into a per-person, per-period feature table that the non-LLM twin can use and the LLM twin can be given in the same form. Families come only from what datasets and papers actually measure. Anything only named in the literature goes on the gap list.
Inputs and outputs. In: C4 records, C3 identity data. Out: a table keyed by (person, period) with one column per feature, each carrying its evidence count and the date of its newest supporting record.
Where the families come from. The [Representing people as features](https://claude.ai/artifact/FiWX6AdUMA8Xs9Bqst2qzL) doc already extracted 14 families from 14 survey and twin datasets. The table below keeps those families and asks one question of each: can it be read from a public figure's own words, and which paper shows that?

|#
 |Family (from the survey datasets)
 |From public text?
 |What measures it
 |
|1
 |Demographics and social position
 |yes, from declared facts
 |Wikidata via [ReFinED](https://arxiv.org/pdf/2207.04108); stated persona facts ([persona triples](https://arxiv.org/pdf/2109.12702))
 |
|2
 |Political identity
 |yes
 |party records, [Voteview](https://voteview.com/about); text ideal points ([TBIP](https://ar5iv.labs.arxiv.org/html/2005.04232), [ask and average](https://arxiv.org/html/2311.16639v3))
 |
|3
 |Religion
 |only when stated
 |persona facts; sensitive under GDPR Art. 9
 |
|4
 |Issue attitudes and values
 |yes, the core
 |stance toward named targets ([stance survey](https://arxiv.org/html/2505.08464v1)); SPIRIT's beliefs and values fields
 |
|5
 |Trust and confidence
 |partly, as stance toward institutions
 |derived from family 4 records
 |
|6
 |Belief strength
 |partly
 |hedged or emphatic labels ([PDC](https://arxiv.org/pdf/2609.20232), kappa 0.53); how often a view is repeated
 |
|7
 |Personality
 |weakly
 |text to Big Five at r = .29 to .34 ([Peters and Matz](https://pmc.ncbi.nlm.nih.gov/articles/PMC11211928/), [meta-analysis](https://iris.unito.it/bitstream/2318/1774663/4/preprint%20Settanni%20et%20al%20meta%20analysis.pdf), [PANDORA](https://arxiv.org/abs/2004.04460v2))
 |
|8
 |Cognitive ability and reasoning
 |no
 |no text-only measure for a named person found
 |
|9
 |Economic preferences
 |no
 |measured only by games and choice tasks
 |
|10
 |Decision tasks and trial behaviour
 |no
 |needs experiments
 |
|11
 |Wellbeing and health
 |excluded
 |sensitive; left out by design
 |
|12
 |Self-written and interview text
 |yes, it is the input
 |the C2 transcripts themselves
 |
|13
 |Revealed behaviour and history
 |yes, for officials
 |votes, rulings, sponsored bills; used as gold answers in C6, not as features
 |
|14
 |Media and social ties
 |partly
 |who appears with whom, from C2 and C3 metadata
 |Two families come from the text-side papers rather than the surveys:

- Stated reasons. [PrimeX](https://arxiv.org/abs/2510.00174v1) pairs each opinion with the person's own explanation, and its authors report that explanations and worldview help opinion prediction. [SOLAR](https://aclanthology.org/2025.emnlp-main.1053.pdf) mines value conflicts from past comments.

- Position over time. [Time-varying ideal points](https://ar5iv.labs.arxiv.org/html/2206.10877) and [dynamic ideal points](https://www.cs.princeton.edu/courses/archive/fall09/cos597A/papers/MartinQuinn2002.pdf) give one dated position per period. This is the input to C8.
Gap list: named in the literature, not measurable here yet. Belief-network centrality ([Brandt et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6676336/)); attitude strength beyond hedging (ambivalence, accessibility, elaboration); two-axis ideology (economic and social); trait facets, HEXACO, Schwartz values and moral foundations; response styles; fitted cognitive parameters; situation features of the question. Full quotes and sources are in the person-features doc's gap note.
What the channel's earlier test showed. On Twin-2K, 50 principal components of free text reached a per-question correlation of 0.077, while hand-designed families plus factors plus text reached 0.223, level with a GPT-4.1-mini twin at 0.217 (results in the person-features doc). My synthesis: start with the hand-designed families above and add learned text features only if they beat them on held-out questions.
Open problems. Families 8 to 10 have no text route at all, so a public-figure twin is blind to them. Whether families 5 and 6 can be read reliably from speech is untested.
Build order. Step 4, after C4 passes its gold set.

## C6 Question and answer generation
What it does. Turns records into test items: a question, its answer options, the person's answer, the date of that answer, and the evidence behind it. These items are what every twin predicts.
Inputs and outputs. In: C4 records, C5 table, recorded choices (votes, rulings). Out: items of the form (person, question, options, answer, answer date, evidence spans, number of independent episodes, corroboration weight from C11, item source).
Three kinds of gold answer, in order of strength.

- A recorded choice: a roll-call vote or a court ruling, dated and unambiguous.

- A consented answer: the person answers survey items, ideally with reasons, as in [PrimeX](https://arxiv.org/abs/2510.00174v1).

- A coded statement: the person's own later words, mapped onto the question's options by C4.
What papers show.

- [Mixture-of-Minds](https://arxiv.org/pdf/2608.06115) mines survey questions from public text. Generated items skewed about 90% toward agreement, so each question is asked in both framings, and train and test questions are mined separately so test questions cannot leak into training.

- Coding free text onto fixed answer codes is near human level for top LLMs, with about 5 points lost on hard items ([Mellon et al.](https://orca.cardiff.ac.uk/177688/1/mellon-et-al-2024-do-ais-know-what-the-most-important-issue-is-using-language-models-to-code-open-text-social-survey.pdf)).

- Questions a person never discussed are much harder to predict: AUC 0.733 against 0.866 for gaps inside questions they did answer ([Kim and Lee](https://arxiv.org/html/2305.09620v3)).

- Poll-level distributions can be predicted well ([MindVote](https://arxiv.org/html/2505.14422v2)), which helps only as a population prior.
My synthesis.

- Reuse the wording of established survey items (GSS, ANES, Pew) wherever a mined question matches one. That gives each item a population answer distribution for the chance baseline in C9.

- An item's answer counts as corroborated only when it rests on at least two independent episodes. Ten articles quoting one interview are one source.

- Every item keeps the date of the answer, not the date of the question, because C7 splits on answer dates.

- Keep the person's stated reason with the answer where there is one. It is a feature for C9 and a check for C10's explanations.
Open problems.

- Generated items lean toward topics the person already talked about, which flatters the twins. C7's unseen-topic family exists to catch this.

- When a person gives two different answers in one period, the item needs both, not a forced single answer (see C11).
Build order. Step 6, after the C7 split rules are frozen, so questions for the test period are mined only from test-period material.

## C7 Holdout, leakage and the time split
What it does. Decides which answers each model may learn from and which it is tested on, so a good score means the model predicted the person, not that it saw or remembered the answer.
Inputs and outputs. In: C6 items with answer dates, model training cutoffs. Out: frozen split files per cut date, with each item tagged by held-out family, plus a contamination flag.
What papers show.

- Leakage in LLM forecasting takes many forms, and training cutoffs are soft: models know some later facts. Use the model's release date plus a buffer, and watch for logical leakage, where the question itself gives the answer away ([Paleka et al.](https://arxiv.org/html/2506.00723v1)).

- [Chronologically consistent models](https://arxiv.org/abs/2502.21206v3) are trained only on text before each date, which removes look-ahead.

- A [contamination probe](https://arxiv.org/abs/2308.08493v3) checks whether a model can complete a held-out item from its start.

- In the EP voting study, the model recalled the party group of 150 of 653 MEPs from the name alone ([Kreutner et al.](https://arxiv.org/html/2506.11798v3)).

- With grouped or time-ordered data, random splits overstate accuracy; split by block ([Roberts et al.](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)).

- Accuracy depends on the split type: AUC 0.866 for gaps within answered questions, 0.860 for earlier years, 0.733 for questions never asked ([Kim and Lee](https://arxiv.org/html/2305.09620v3)).
My synthesis: the split design.

- Split unit: the source episode. One interview or podcast never straddles train and test.

- F1, within-period: random episodes inside the training window. An easy check, not the headline.

- F2, forward in time: everything after cut date T, with a gap of 1 to 3 months, over several cut dates T1 < T2 < T3. This is the honest "predict this person" number.

- F3, unseen topic: topic clusters the person never discussed before T.

- F4, contamination-flagged: items the LLM completes from the name and a prefix, or dated before the model's release plus buffer. Reported, but kept out of headline LLM numbers.

- Ceiling: a public figure has no retest, so use self-consistency: how often the person gives the same answer twice within a short window, such as two podcasts in the same month.

- Freeze rule: prompt and feature work uses earlier cut dates only. The final cut date is touched once.
Open problems. The self-consistency ceiling is my proposal and is not validated anywhere. Soft cutoffs mean no buffer is provably safe.
Build order. Step 5, before any model exists. Freezing the split first is what keeps the comparison honest.

## C8 Belief change and the person vector over time
What it does. Estimates where a person stands on each topic in each period, separates real change from noise and from changes of medium, and summarises the person as a small vector whose movement can be tracked.
Inputs and outputs. In: dated stance records from C4 with medium tags. Out: per topic, a stance series with uncertainty and changepoint probabilities; per person, a low-dimensional position per period; per claimed change, P(position at t2 > position at t1).
What papers show.

- Dynamic ideal points are the reference model. Positions follow a random walk; the dynamic model classified 76% of Supreme Court votes against 74% for a fixed one, and reports change as a probability rather than a point difference. Trends survived one smoothing setting and flattened at a tighter one, so the smoothing is an assumption to test ([Martin and Quinn](https://www.cs.princeton.edu/courses/archive/fall09/cos597A/papers/MartinQuinn2002.pdf)). [emIRT](https://imai.fas.harvard.edu/research/fastideal.html) fits these in minutes instead of days.

- Comparability across media and years needs bridging items, the same issue seen in both settings ([Bailey](https://ideas.repec.org/a/wly/amposc/v51y2007i3p433-448.html)). Medium effects must be estimated, as pollster "house effects" are in [Jackman](https://simonjackman.netlify.app/publication/jackman-pooling-polls-election-2005), or a move from a friendly podcast to a hostile interview looks like a change of view.

- The closest end-to-end match: [Steel and Ruths](https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/2605/2605.20363v2.pdf) took 26.3M posts by 4,404 Canadian politicians and influencers, classified stance per target, turned it into smooth latent trajectories with Gaussian-process factor analysis, and forecast with 33% lower error than "no movement" at 360 days. Stance from TikTok speech transcripts fell to F1 about 0.51.

- Persistence is hard to beat. Four classic opinion-dynamics models calibrated on European Social Survey waves explained about zero variance beyond "next wave equals last wave" ([Moor-Smith and Carpentras](https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/2602/2602.00876v1.pdf)).

- Most attitudes are settled. In GSS panels a stable core plus noise fit 71% of variables and durable change 16% ([Vaisey and Kiley](https://pmc.ncbi.nlm.nih.gov/articles/PMC8715548)). Only 45 to 55% gave the same answer six months apart, because people sample considerations ([Zaller and Feldman](https://calgara.github.io/Pol157_Spring2019/Zaller_Feldman1992.pdf)).

- Traits are near fixed in adults: rank-order stability plateaus around .74 ([Roberts and DelVecchio](https://stafforini.com/works/roberts-2000-rankorder-consistency-personality/)).

- Structure: identity components (party, ideology) are more central than specific policies, and loosely connected issues change more easily ([Brandt et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6676336/)). [Changepoint detection](https://arxiv.org/abs/0710.3742) gives the probability of a flip; [dynamic topic models](https://www.cs.columbia.edu/~blei/papers/BleiLafferty2006a.pdf) track what a person talks about, apart from their stance.

- Protocol: [Adaptive Digital Twins](https://arxiv.org/html/2612.16747) predict, reveal the truth, then update, strictly in time order, though it scores text similarity, not stance. [TSN4PI](https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/2608/2608.17987v1.pdf) is a warning: self-made labels and a split that is not clearly by time gave 99.99% "accuracy".
My synthesis: a two-layer model.

- Layer 1, per topic: an ordinal dynamic ideal-point model or GP factor model, with a medium effect, a stated and sensitivity-tested smoothing level, and changepoint detection for sudden flips.

- Layer 2, the person vector: a few latent dimensions per period, with identity dimensions kept as their own coordinates, plus near-fixed trait estimates.

- Calling a change real needs all four: the noise level measured from same-period repeats; a stable-core model compared against a lasting-change model; P(t2 > t1) high with medium controlled; and at least k independent episodes.

- Default belief: a stable core plus noise. Change has to be shown, not assumed.
Open problems.

- No paper joins per-source reliability with time-varying truth for one person's beliefs (see C11).

- Keeping several latent dimensions meaning the same thing across years.

- Speech-derived stance is much noisier than written stance.
Build order. Step 8. It becomes rung B6 of the non-LLM twin once enough people and periods exist.

## C9 The first non-LLM twin
What it does. Predicts the person's held-out answers from the C5 table alone, with rules, trees and simple statistics. It is the bar every LLM twin must clear, and its rule paths are a readable explanation of each prediction.
Inputs and outputs. In: the C5 feature table and C6 items before cut date T. Out: for each held-out item, a probability for each answer option, plus the rule path or neighbours that produced it.
What papers show.

- Given the same inputs, a random forest beat the best zero-shot LLM on individual answers: 58.3% against 52.1% exact, with majority at 46.6% ([Ku et al.](https://arxiv.org/pdf/2607.03091)). On ANES 2020, a random forest matched or beat LLMs on individual F1, while LLMs matched the shape of the distribution better ([Miranda and Balbi](https://pmc.ncbi.nlm.nih.gov/articles/PMC12468613/)).

- A backed-off demographic lookup tied the best LLM on GSS and beat all LLMs by 14 to 22 points on WVS; reordering options flipped about 10% of LLM answers ([Chen, Zhu and Zheng](https://arxiv.org/pdf/2607.26348)).

- The modal answer of the most similar items had the lowest cell-level error in imputation ([Holtdirk et al.](https://arxiv.org/html/2606.09351)).

- Ridge on the person's own rating history (0.330) beat the LLM twin (0.277); twin outputs added as features to the ridge did best ([Ye et al.](https://arxiv.org/pdf/2611.28692v1)). In Park et al., gradient-boosted trees reached 72.6% against 72.8% for the best prompted twin.

- TF-IDF classifiers beat LLM agents at predicting social media reactions, MCC 0.36 against 0.29 ([Bojic et al.](https://arxiv.org/abs/2604.19787)).

- The "if-else tree" has principled forms: [fast-and-frugal trees](https://dlab.sauder.ubc.ca/sjdm/journal/17/17217/jdm17217.html) matched random forests at 0.83 balanced accuracy using under 2 cues per case; [CORELS](https://jmlr.org/papers/v18/17-716.html) gives optimal short rule lists; [GOSDT](https://proceedings.mlr.press/v119/lin20g.html) gives optimal sparse trees; [RuleFit](https://arxiv.org/pdf/0811.1679) gives readable rule sets near boosting accuracy. [TabPFN](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) is the strongest small-data tabular model and sees no text, so it cannot leak what it knows about a famous person.
My synthesis: the baseline ladder. Every rung is scored on every held-out family.

|Rung
 |Baseline
 |Why it is there
 |
|B0
 |chance, or the population answer to the same survey item
 |sets the floor of the scale
 |
|B1
 |persistence: the person's last stance on the topic, or their long-run mean
 |usually the strongest simple predictor of the future
 |
|B2
 |camp line: the party, court bloc or peer group's majority
 |identity predicts many stances
 |
|B3
 |nearest neighbours: answers to the person's most similar past items
 |lowest cell error in imputation
 |
|B4
 |rules: fast-and-frugal trees, CORELS, GOSDT, RuleFit
 |the readable if-else twin
 |
|B5
 |random forest, gradient-boosted trees, TabPFN
 |the fair tabular-ML twin
 |
|B6
 |dynamic ideal points or GP factors from C8
 |needs a panel of comparable people
 |The honest floor is the best of B1, B2 and B3. A twin that does not beat it is not modelling the person.
Open problems. No paper compares a Bayesian-network or belief-network twin with an LLM twin on held-out individual items. Item parameters for B6 need other people answering the same items, which argues for building a small panel (for example, one legislature or one court) rather than isolated individuals.
Build order. Step 7. B0 to B3 come first because they need no training; B4 and B5 next; B6 once C8 exists.

## C10 LLM twins and the comparison harness
What it does. Builds LLM twins of the person from material dated before T, and scores them against the C9 ladder on the same held-out items, under the same rules.
Inputs and outputs. In: the C5 table, the raw C2 text before T, and the C6 items. Out: one score sheet per twin and per baseline, broken down by held-out family (F1 to F4) and by topic, plus each twin's cited evidence.
What papers show.

- On Twin-2K, the earlier test in this channel scored a GPT-4.1-mini twin at r 0.217 against 0.223 for the feature stack; text-only features (50 principal components) reached 0.077. See [Representing people as features](https://claude.ai/artifact/FiWX6AdUMA8Xs9Bqst2qzL).

- In Park et al., interview-conditioned twins reached 72.8% normalised accuracy, a fine-tuned Qwen twin 75.2%, and gradient-boosted trees on the same answers 72.6%.

- Twins are fragile to prompt order: about 10% of answers flip when the options are reordered ([Chen, Zhu and Zheng](https://arxiv.org/pdf/2607.26348)). Fine-tuning a LoRA twin on one person's history made it worse by 0.183 ([Ye et al.](https://arxiv.org/pdf/2611.28692v1)).

- Cited evidence is often not real support: ALCE found about half of generated statements lacked full support, and [Wallat et al.](https://arxiv.org/abs/2412.18004) found 57% of citations unfaithful to how the answer was reached.

- Public figures leak: an LLM recalled the votes of 150 of 653 MEPs from their names alone. Probes such as name-only prompts and [Golchin and Surdeanu](https://arxiv.org/abs/2308.08493)'s guided completion detect some of this.
My synthesis: the harness.

- Same information budget. Each twin is run in two arms: the C5 table only (direct comparison with C9) and raw text only. Text after T is never shown.

- Families scored apart. F1 within-period, F2 forward, F3 unseen topic and F4 contamination-flagged are never pooled into one number.

- Metrics. Exact match, mean absolute error on ordinal items, Brier score and log loss, so a twin is paid for calibrated uncertainty, not only the top answer.

- Above-floor share. The share of items where the twin beats max(B1, B2, B3), with a paired bootstrap interval, normalised to the self-consistency ceiling from C7.

- Wrong-person swap. The twin of person A answers as person B; a twin that scores nearly as well on B is modelling the population, not the person.

- Stability. Flip rate under option reordering and paraphrase.

- Change scoring. For items whose answer moved between periods, the twin is scored on predicting the direction of change, not only the level.

- Evidence check. Every record a twin cites must exist and must pre-date T; a twin citing later evidence is a leak, scored as a failure.

- Hybrid arm. Twin outputs fed as features to the C9 model, since that beat both in Ye et al.

- Freeze. Prompts, models and cut dates are fixed before the test split is opened.
Open problems. No standard exists for scoring direction of change in a single person. The contamination probes catch recall of a name, not paraphrased recall of a stance.
Build order. Step 9, after the C9 ladder has a score sheet to beat.

## C11 Evaluation, corroboration and weighing on proof
What it does. Answers two separate questions for every held-out item. First, what does the evidence say the person's answer was at time t, and how sure are we (the corroborated answer)? Second, how good was each twin's prediction, and was its cited evidence real support (the score)?
Inputs and outputs. In: C4 records with their sources, C6 items, C9 and C10 predictions with cited records. Out: for each (person, item, time window), a corroborated answer with a probability and a list of independent supporting sources; for each twin, a prediction score and a separate evidence score; risk-coverage curves when twins abstain.
What papers show.

- Attribution. [AIS](https://arxiv.org/abs/2112.12870v2) defines what it means for an answer to be supported by identified sources; [attributed QA](https://arxiv.org/abs/2212.08037v2) turns that into an evaluation. In [ALCE](https://arxiv.org/abs/2305.14627), even the best models lacked complete citation support about half the time. [Wallat et al.](https://arxiv.org/abs/2412.18004) found up to 57% of citations post-rationalised rather than used.

- Corroboration with learned source reliability. [Dawid and Skene](https://ideas.repec.org/a/bla/jorssc/v28y1979i1p20-28.html) estimate each observer's error rates and the hidden true label without gold labels. The [truth discovery survey](https://ar5iv.labs.arxiv.org/html/1505.02463) covers joint source weights and truths, including copy detection for sources that share errors. [RA-RAG](https://arxiv.org/pdf/2410.22954v5) estimated source reliability without labels and reached 0.552 accuracy against 0.312 for plain majority with adversarial sources. [MADAM-RAG](https://arxiv.org/html/2504.13079v2) keeps several valid answers instead of forcing one.

- Calibration and abstention. Multiple-choice LLM probabilities are fairly calibrated but need rescaling ([Kadavath et al.](https://ar5iv.labs.arxiv.org/html/2207.05221)). [Selective classification](https://ar5iv.arxiv.org/html/1705.08500) sets an abstention threshold with a risk bound. [Conformal factuality](https://arxiv.org/pdf/2402.10978) gives coverage guarantees but assumes exchangeable data.

- Scoring. [Strictly proper scores](https://apps.dtic.mil/sti/html/tr/ADA459827/index.html) (log, Brier, CRPS) reward honest probabilities. [D'Ecclesiis et al.](https://arxiv.org/html/2611.00256) validate synthetic respondents on predictive, distributional and substantive dimensions, scored separately. [Paleka et al.](https://arxiv.org/abs/2506.00723v1) list the ways temporal leakage spoils forecasting evaluations.
My synthesis.

- Proof is time-indexed. A person's beliefs change, so "one true answer per question" and exchangeability both fail. The corroboration model needs a truth that can move over time: a dynamic Dawid-Skene, or truth discovery with a random walk as in Martin-Quinn. I found no paper that does this for one person's beliefs; it is the main new method this plan needs.

- Count sources, not copies. Ten articles quoting one interview are one source. Re-quotes are traced to the original utterance (C3 provenance tags) before they count as corroboration.

- Weights by source type. A direct first-person statement weighs more than a paraphrase by a host, which weighs more than a third-party claim; a vote is a forced choice under party pressure. Dawid-Skene learns these weights per item type rather than us fixing them by hand.

- Two scores. A twin can be right with fake evidence or wrong with real evidence. The prediction score (Brier, log loss) and the evidence score (do cited records exist, pre-date T, and does removing them change the prediction) are reported side by side, never merged.

- Abstention. Twins may say "not enough evidence"; report accuracy against the share answered.

- Ceiling. Public figures have no retest, so the proxy ceiling is the agreement between their own time-adjacent statements on the same topic. This proxy is not validated.
Open problems. A time-indexed truth model for one person's beliefs; validating the self-consistency ceiling; a reliable automatic check that a cited passage was actually used.
Build order. The scoring code and evidence checks are built alongside C7 (Step 5), so every later step is scored the same way. The corroboration model comes after C8, since it shares the time model (Step 8).

## C12 Face, voice and psych observation
What it does. Turns video and audio into observed, non-verbal features (facial action units, head pose, prosody statistics) with provenance, and tests whether they add anything over the person's own words. It is an optional add-on, not part of the core pipeline.
Inputs and outputs. In: video and audio from C2, aligned to the speaker segments from C3. Out: per segment, observed features only (action units with context, pitch and rate statistics), never an inferred emotion, trait or belief label. Plus one ablation result: held-out gain over text-only, per family.
What papers show.

- Text is the validated signal. Zero-shot LLMs on a person's posts reached r 0.29 with self-reported personality ([Peters and Matz](https://pmc.ncbi.nlm.nih.gov/articles/PMC11211928/)); a meta-analysis of social media traces found 0.34 ([Settanni et al.](https://iris.unito.it/bitstream/2318/1774663/4/preprint%20Settanni%20et%20al%20meta%20analysis.pdf)). [Wright et al.](https://pubmed.ncbi.nlm.nih.gov/41617861) scored video diaries well by having an LLM ensemble read the transcripts, not the pixels.

- Faces. Political orientation from naturalistic photos reached about 72% pairwise AUC ([Kosinski 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7801376)), but only r 0.22 once self-presentation was controlled, and r 0.13 on 3,401 politicians ([Kosinski et al. 2024](https://arxiv.org/abs/2303.16343v4)). [Agüera y Arcas, Todorov and Mitchell](https://gwern.net/docs/www/medium.com/2b3924a875937ddbd65ab929c6d4a39d22ff7e3e.html) showed that grooming and photo choices explain much of such signals.

- Expressions are not emotions. Facial configurations relate to emotions only weakly, and automated action-unit coding scored F1 below 0.65 outside the lab ([Barrett et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856)).

- Labels can be stereotypes. First Impressions labels measure how a person looks to raters, with gender, attractiveness and age biases ([Jacques et al.](https://ar5iv.labs.arxiv.org/html/2011.14906)). Voices mostly carry the listener's stereotype ([Skuk et al.](https://link.springer.com/article/10.1007/s10919-025-00480-5)). Multimodal LLMs got about half their correct personality ratings without grounded cues ([MM-OCEAN](https://arxiv.org/abs/2605.22109)). An LLM rater can be stable and still not valid, with all trait correlations below 0.30 ([Zhu, Jin and Coifman](https://arxiv.org/pdf/2507.14355)).

- Physiology. A preregistered replication found no link between threat physiology and conservatism, with Bayes factors of 6 to 12 for the null ([Bakker et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7306406)).

- A useful dataset shape. [UDIVA](https://ar5iv.labs.arxiv.org/html/2012.14259) pairs multi-camera interaction and heart rate with self- and peer-reported personality; small and lab-based.
Consent and licensing. This is the component with the heaviest legal cost.

- The EU AI Act bans biometric categorisation to deduce political opinions or beliefs, in force since 2 February 2025, and emotion inference from biometrics at work and in education ([Art 5(1)(f), (g)](https://artificialintelligenceact.eu/prohibited-ai-practices-under-the-ai-act/)). Text-only inference is not biometric.

- GDPR [Art 9](https://gdpr-info.eu/art-9-gdpr/) covers biometric identification and political opinions; inferring beliefs from face or tone is the weakest case for the "manifestly made public" exception ([Meta v Bundeskartellamt](https://privacymatters.dlapiper.com/2023/07/eu-cjeus-landmark-decision-in-meta-vs-bundeskartellamt/)).

- Illinois [BIPA](https://ilga.gov/Legislation/publicacts/view/103-0769) needs written consent before face geometry or voiceprints are taken from Illinois residents.

- [YouTube's terms](https://www.youtube.com/static?template=terms) forbid scraping and collecting faces; the [Spotify developer policy](https://developer.spotify.com/policy/) forbids training models and building user profiles.
My synthesis. I found no study showing that face, voice or physiology improves held-out prediction of a person's specific beliefs over that person's own text. Until one does, the plan is text-only. If this component is built at all, it runs as a single ablation on consented data (for example a UDIVA-style licence, or volunteers), stores observed features with provenance, and must beat a "presentation and photo metadata" baseline before it counts.
Open problems. The incremental-value test itself; consented multimodal data linked to a person's real answers; legal advice before any EU or Illinois use.
Build order. Last, and only as an ablation (Step 10).

## Build order
The order follows one rule (my synthesis): nothing is built until the thing that scores it exists, and the cheapest strong baseline comes before any LLM.

|Step
 |Component
 |What gets built
 |Done when
 |
|1
 |C1
 |Phase 1 cohort and source check: five or six named interviewees with long, dated public records, Ben Affleck first (nothing collected on him until Umang says so). Legislators and justices move to phase 2, volunteers to phase 3
 |terms written down per source; five or six people chosen
 |
|2
 |C2, C3
 |Transcripts with word times and speaker labels, linked to the named person, on a gold set of about 20 episodes
 |diarization and naming errors measured on the gold set
 |
|3
 |C4
 |Record schema and extractor, with a gold set of 50 growing to 200 hand-checked records
 |precision at least 0.90 and recall at least 0.75 on the gold set
 |
|4
 |C5
 |The person-by-feature table, families from what papers measure
 |each column traced to a paper or dataset; gap list kept apart
 |
|5
 |C7, C11 scoring
 |Time split frozen (F1 to F4), contamination probes, scoring code and evidence checks
 |split and test cut date fixed before any model is fitted
 |
|6
 |C6
 |Held-out items with answers and evidence
 |every item has a dated answer and its source records
 |
|7
 |C9
 |Baseline ladder B0 to B5
 |a score sheet per family with the honest floor
 |
|8
 |C8, C11 corroboration
 |Dynamic model of the person vector (B6) and the time-indexed corroboration model
 |trajectories with uncertainty; change points flagged
 |
|9
 |C10
 |LLM twins in both arms, plus the hybrid
 |scored against the ladder on the frozen test cut
 |
|10
 |C12
 |Optional face and voice ablation on consented data
 |held-out gain over text-only, or dropped
 |

## Open problems and gap list
Open problems no paper I found has solved.

- A time-indexed truth model for one person. Corroboration methods assume one fixed true answer; dynamic ideal-point models assume clean votes. Combining them for a person's changing, noisy, multi-source statements is new work (C11, C8).

- A leak-free twin for public figures. LLMs may already know the person's later stances. Probes catch recall from a name, not paraphrased recall (C7, C10).

- A ceiling without a retest. Public figures never retake a survey; self-consistency between time-adjacent statements is an unvalidated stand-in (C7, C11).

- Named people with dated speech and their own survey answers. No public dataset pairs a named person's interviews over years with that person's survey answers; legislators and judges with votes are the nearest (C1).

- Scoring direction of change. No standard metric for whether a twin predicts that one person's stance moved, and which way (C10).

- A non-LLM belief-network twin. No paper compares a Bayesian-network or belief-network twin with an LLM twin on held-out individual items (C9).

- Multimodal gain over text. No study shows face, voice or physiology adds held-out prediction over the person's own text (C12).

- Law. How "manifestly made public" applies to inferred beliefs, whether a named-person twin counts as profiling under GDPR Art 22, and defamation or right-of-publicity exposure were not settled here.
Gap list: features named in the literature but not measured in public text datasets (from C5, kept apart from the feature table, per Umang's rule that families come bottom up from what papers measure).

- Belief-network centrality (which beliefs hold others in place)

- Attitude-strength dimensions beyond extremity (certainty, importance, accessibility)

- Two-axis ideology (economic and social) per person over time

- Personality facets, HEXACO, Schwartz values and moral foundations measured from public speech rather than questionnaires

- Response styles (acquiescence, extremity) outside surveys

- Fitted cognitive parameters (risk, time preference) for named people

- Situation features: who is asking, the audience, the stakes

## Proposed free checks and next steps
None of these has been run. Each uses free, public data and a laptop or a free notebook; none needs a sign-up, paid data or paid compute. They are listed in the order I'd run them.

- Source check. For each phase 1 candidate other than Ben Affleck, count dated interviews, podcast episodes and posts from public listings, and write down each source's terms, without downloading anything. Also record the terms for NewsInterview, the Public Discourse Corpus and PANDORA. ParlSpeech, Voteview, ConvoKit and the Congressional Record wait for phase 2.

- Baselines on existing data. Run B0 to B5 on Twin-2K-500 and on ConvoKit Supreme Court votes, to see how high the honest floor sits before any LLM is involved.

- Self-consistency ceiling. For five to ten justices, measure how often their votes agree across adjacent terms on similar cases. Gives a first ceiling number for public figures.

- Contamination probe. Ask an already-available model to complete a phase 1 candidate's stated view from the name alone, on statements dated before and after its training cutoff, using a candidate other than Ben Affleck. Measures how big the leakage problem is for famous people, which decides how much weight the prospective test in Phase 1, section 4 has to carry.

- Gold set. Hand-label speaker turns and 50 stance records from about 20 Public Discourse Corpus interviews, to measure C2 to C4 errors before scaling.

- Decided. On Dec 11, 2026 Umang picked named interviewees for phase 1, with Ben Affleck as the first subject. Still open for Umang: when work on Ben Affleck starts, and which other candidates join him.

## Sources
Every paper is linked in its component above. Full notes, with what was verified and what was not, are in the channel's research files: research/decode-predict/_research/A-ingest-extract-qa.md (C2 to C4, C6), B-time-holdout-baselines.md (C7 to C10) and C-sources-multimodal-consent-eval.md (C1, C11, C12).
Earlier work this plan builds on:

- [Representing people as features](https://claude.ai/artifact/FiWX6AdUMA8Xs9Bqst2qzL): the 14 feature families and the dataset tests on Twin-2K, PRISM, GlobalOpinionQA and Psych-101.

- [Research database design](https://claude.ai/artifact/JNnmwBHSfM71BMxCSPeE8i): record schema, pipeline and quality targets reused in C4.

- [Reframe: modeling people as a system](https://claude.ai/artifact/1KZ1vNw8DeqMK8HX5FoqmS): the treatment-effect framing.
Key anchors by component:

- C1: [Voteview](https://voteview.com/about), [ConvoKit Supreme Court](https://convokit.cornell.edu/documentation/supreme.html), [Public Discourse Corpus](https://arxiv.org/pdf/2609.20232), [PrimeX](https://arxiv.org/abs/2510.00174)

- C7: [Paleka et al.](https://arxiv.org/abs/2506.00723v1), [Golchin and Surdeanu](https://arxiv.org/abs/2308.08493)

- C8: [Martin and Quinn](https://ideas.repec.org/a/cup/polals/v10y2002i02p134-153_00.html)

- C9: [Ku et al.](https://arxiv.org/pdf/2607.03091), [Ye et al.](https://arxiv.org/pdf/2611.28692v1), [FFTrees](https://dlab.sauder.ubc.ca/sjdm/journal/17/17217/jdm17217.html)

- C11: [Dawid and Skene](https://ideas.repec.org/a/bla/jorssc/v28y1979i1p20-28.html), [truth discovery survey](https://ar5iv.labs.arxiv.org/html/1505.02463)

- C12: [Kosinski et al. 2024](https://arxiv.org/abs/2303.16343v4), [EU AI Act Art 5](https://artificialintelligenceact.eu/prohibited-ai-practices-under-the-ai-act/)
