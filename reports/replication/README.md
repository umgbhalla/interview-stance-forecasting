# R3 · Second-person interview inventory

**Recommend Michael Moore for a research replication.** He is a filmmaker who also
discusses public policy. Among candidates with at least 100 screened interview
pairs he has the most distinct dates (23) and ties for the most active years
(nine). Removing the busiest day leaves 90 pairs. Sean Penn has a similar
total but only 43 pairs outside his busiest day. Bill Maher has more pairs
but only 12 dates. Moore's four-year gap between 2012 and 2016 limits the
temporal comparison. Check rights before any release.

[Annual counts](yearly.csv) cover 2000–2020 for the MediaSum screen and
2011–2025 for FOMCBench. A missing candidate-year inside a screened source
means zero qualifying pairs in that search. Years outside its coverage are
unknown. Counts describe **sourcing eligibility**. They do not estimate
how many answers contain a gradable stance, or how many appearances would
remain after a full replay audit.

## Interview shortlist

Five people have at least 100 pairs in [MediaSum](https://huggingface.co/datasets/nbroad/mediasum).
The other nine positive interview screens are in the CSV.
The same interview screen yielded zero for Mario Draghi, Janet Yellen and
Jerome Powell. The source search was limited to the named guests and hosts
in the [counter](../../src/decode_predict/replication_inventory.py).

| Candidate | Pairs | Dates | Largest day | Year and qualifying pairs |
|---|---:|---:|---:|---|
| Michael Moore | 113 | 23 | 23 | 2007 · 5, 2008 · 21, 2010 · 20, 2011 · 23, 2012 · 3, 2016 · 6, 2017 · 11, 2018 · 12, 2019 · 12 |
| Christine Lagarde | 108 | 22 | 14 | 2009 · 2, 2010 · 14, 2012 · 11, 2013 · 4, 2014 · 18, 2015 · 19, 2017 · 2, 2018 · 18, 2019 · 20 |
| Angelina Jolie | 101 | 19 | 32 | 2001 · 25, 2005 · 7, 2006 · 57, 2007 · 3, 2008 · 2, 2009 · 1, 2010 · 2, 2012 · 1, 2014 · 3 |
| Bill Maher | 183 | 12 | 45 | 2000 · 8, 2002 · 20, 2006 · 42, 2008 · 72, 2010 · 35, 2011 · 4, 2012 · 2 |
| Sean Penn | 116 | 10 | 73 | 2005 · 8, 2006 · 73, 2010 · 33, 2020 · 2 |

## Separate press-conference screen

[FOMCBench](https://huggingface.co/datasets/fomcbench/fomcbench) provides
named chair replies to reporters. Jerome Powell has 1,174 pairs on 61 dates,
Janet Yellen 224 on 16 dates and Ben Bernanke 213 on 12 dates. These
institutional exchanges would change both the interview setting and topic mix.
Keep them separate from the broadcast sample. The CSV reports all three by year.

## Other leads outside the totals

The [Fresh Air archive](https://freshairarchive.org/segments/george-clooney-journey-good-night)
has additional named exchanges, but NPR overlap and rebroadcasts need review.
Publisher rights apply. Government transcripts also identify
[George Clooney](https://www.govinfo.gov/content/pkg/CHRG-112shrg75020/html/CHRG-112shrg75020.htm)
and [Sean Penn](https://www.govinfo.gov/content/pkg/CHRG-113hhrg81165/html/CHRG-113hhrg81165.htm)
as witnesses. Exclude prepared statements and third-party mentions from any
future question count. No assumed yield from these sources enters the table.

The print screen found 28 Christine Lagarde interview listings in the ECB's
English indexes for 2020–2023 and 21 for Mario Draghi in 2011–2019. A listing
can refer to an interview without identifying each speaker. Examples of
labelled exchanges include [Lagarde with LENA](https://www.imf.org/en/news/articles/2017/04/17/tr041217-transcript-of-an-interview-with-imf-lagarde-with-lena)
and [Draghi with The Wall Street Journal](https://www.ecb.europa.eu/press/inter/date/2012/html/sp120224.en.html).
Check individual outlet rights and [ECB conditions](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html)
before reuse. For Moore, [December 26](https://truthout.org/video/michael-moore-us-pays-more-for-health-care-doesnt-call-it-a-tax/)
and [December 30, 2019](https://truthout.org/video/michael-moore-democrats-must-not-ignore-voters-of-color/)
are publication dates. Check for excerpts from one recording before assigning
separate appearances. No redistribution rights are assumed for these leads.

The [UNHCR UK interview](https://www.unhcr.org/uk/news/interview-angelina-jolie)
published October 21, 2002 identifies Jenny Lange and Angelina Jolie. Eleven
question turns have labelled replies. The [Tim Ferriss web transcript](https://tim.blog/arnold-schwarzenegger-transcript/)
and [PDF](https://tim.blog/wp-content/uploads/2018/07/60-arnold-schwarzenegger.pdf)
both cover episode 60 with Arnold Schwarzenegger. Treat them as one lead.
The PDF reserves all rights. Neither lead is in the annual counts.

A spot check illustrates how the named-host rule affects coverage. On June 11,
2012 and May 1, 2014 the Lagarde interviews passed the mechanical screen with
11 and 12 pairs respectively before deduplication. On September 23, 2013 all
13 adjacent candidates failed the full host name requirement. Only the surname
Amanpour appeared in the program title and speaker labels. Four pairs from
other dates remain in 2013. On May 12, 2016 a malformed host label conflicted
with Christiane Amanpour’s full name. The screen rejected six surname-only
prompts and the malformed prompt. No 2016 Lagarde pairs qualified. The
missing year reflects attribution uncertainty.

### Print leads for the interview shortlist and peers

The print team could read the first two interviews through the public index.
The counts below measure guest labels only. The remaining entries are index
leads. Access was restricted on some pages. Publisher rights apply throughout.
Use original interview dates when checking for reprints. No print counts
have been added to the broadcast totals.

| Candidate | Original year | Evidence and screening decision |
|---|---:|---|
| George Clooney | 2012 | [Norman Lear interview](https://www.interviewmagazine.com/film/george-clooney), 47 guest labels. Check first for print coverage. |
| Bill Maher | 2008 | [David Steinberg interview](https://www.interviewmagazine.com/film/bill-maher), 29 guest labels. |
| Michael Moore | 1998, 2017 | [Filmmaker](https://filmmakermagazine.com/archives/issues/spring1998/big_one.php) and [Harvey Fierstein interview](https://www.interviewmagazine.com/culture/michael-moore). Check speaker roles and availability before extending coverage. |
| Angelina Jolie | 1997 | [Jon Voight exchange](https://www.interviewmagazine.com/film/angelina-jolie-jon-voight-give-each-other-acting-tips), reposted in 2013. |
| Arnold Schwarzenegger | 1991 | [Broeske interview](https://www.interviewmagazine.com/film/new-again-arnold-schwarzenegger), reprint. |
| Sean Penn | 1995 | [Graham Fuller interview](https://www.interviewmagazine.com/film/new-again-sean-penn), reprinted in 2012. |
| Matt Damon | 2021 | [Conversation with George Clooney](https://www.interviewmagazine.com/film/george-clooney-and-matt-damon-are-still-trying-to-figure-it-out). Damon interviews Clooney. Exclude his prompts from Damon answers. |

## Rules and limits

- Count one adjacent host question and respondent answer with a valid calendar
  date. The question must end in a question mark. Both turns need word content.
  Count a compound turn once. Declarative prompts and interrupted exchanges
  can be missed. The dates are source dates, not independent events.
- For MediaSum, require a source URL and the full guest name in the speaker
  labels. Resolve a bare guest surname only when unambiguous in the transcript.
  Require the host's full name in the labels or program title and reject conflicting
  surname matches. Skip marked clips, voice-overs, cross-talk, inaudible turns
  and commercial breaks. Source attribution and unmarked clips still need review.
- For FOMCBench, use the supplied pair with chair, reporter and outlet. Use
  train, dev and combined test once. Ignore evasion labels. These are the
  source's partitions, unrelated to the Affleck evaluation windows.
- Within each source and guest, count identical case-folded question and answer
  word sequences once, on the earliest date. This can collapse short exchanges
  that genuinely repeat. Edited replays can survive. Before any extraction,
  verify attribution, consolidate appearances and freeze a new split.
- No interviews were added to the project. The screen retained only aggregate
  counts. No raw text, quotes, per-turn IDs, labels or predictions are released.

## Access and reuse

Both sources are free to read. The same terms apply to every candidate within
each source.

- **MediaSum** — The [authors](https://github.com/zcgzcgzcg1/MediaSum)
  specify research use only. The [Hub card](https://huggingface.co/datasets/nbroad/mediasum)
  tags CC BY-NC-SA 4.0 but its licence section says no licence is specified.
  Treat the CNN and NPR material as research-only. The tag does not establish
  permission to republish transcripts or license new records under CC BY 4.0.
- **FOMCBench** — The [release licence](https://huggingface.co/datasets/fomcbench/fomcbench/blob/main/LICENSE)
  is CC BY 4.0, with attribution and changes indicated. The [Federal Reserve Board](https://www.federalreserve.gov/disclaimer.htm)
  describes its material as public domain unless otherwise indicated and
  distinguishes third-party material.

## Reproduce the counts

Use the existing MediaSum JSON-lines files named train.json, validation.json
and test.json. The command verifies the SHA-256 of each input, streams three
pinned FOMCBench files in memory and prints counts only. It requires network
access to Hugging Face and no credentials.

```sh
uv run --locked python -m decode_predict.replication_inventory "$MEDIASUM_DIR"
```

The two runs agreed byte for byte. SHA-256 of yearly.csv is
`5ea1fdfd0b8aebdecbcd969a3b6f714a2e81fd91c38afdbb0a3410cf8c5b5b20`.
