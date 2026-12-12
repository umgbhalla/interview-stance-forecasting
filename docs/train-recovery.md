# TRAIN review and ingest handoff

The frozen #4530 split and #4756 comparison are unchanged. No new
extraction batch or held-out run is approved. The legacy pilot checks
in haiku-pilot.md describe earlier runs. They cannot authorize scaling.

## Frozen ingest fields

Keep original files, host wording, unmasked answers, source offsets and
review material under data/raw. Every source needs a stable episode ID,
ISO publication date, show or interviewer, URL, attribution method and
content SHA256. Record the provenance of that date and review the actual
appearance date for reuploads. Keep publisher speaker labels as primary
and mark reviewed caption ranges separately. Link each answer turn
to its preceding host unit. Preserve the whole turn and half-open offsets
within that turn. Flag absent questions explicitly. Never substitute an
answer rewrite for a host prompt.

For a separate future split, finish the census and assign appearances
before choosing the time cut. Resolve missing dates and sources spanning
the cut before freezing. Use a new manifest and pin its split hash before
any label extraction. Do not move rows in #4530.

Run `python -m decode_predict.appearances` with the frozen local sources.
Within two days and the same show, compare sets of five-word shingles on
speaker turns. At Jaccard ≥ 0.30 collapse transitive matches and keep
publisher text first. A held-out candidate stops the check before reading
its text. No same-show pair met the date screen in the 57-episode frame.
The 119 unique TRAIN questions have 195 linked labels. Reuploads under
different channel names can escape the screen. Check show aliases before
adding sources.

## Host input version

Use the private dataset paths in train-artifacts-20261212.csv. The
host_inputs_v3 table contains all 119 TRAIN questions. It uses reviewed
target type and reference topic parent, leaf and policy flag. Original
host text is masked with deterministic name and title replacements and a
target type marker if absent. The table omits answers, raw target text,
review notes and machine labels. The 105 screened feature IDs include
two additional X/N exclusions, leaving 103 eligible for new diagnostics.
The old R3 machine host tags scored 86/119 target and 63/119 topic on
the independent review. Use them only for historical analysis.

## Independent checks

The local gold100-passages.csv is a blind draw from 115 distinct
eligible TRAIN host turns, including replies without an extracted stance.
The design records the seed, blocked IDs, inclusion probabilities and
frame digest. Exclusion applies to whole turns and their questions.
There are 28 replies under 40 characters. Record missing judgments
explicitly. Reserve all 100 questions and corresponding turns from future
audits. Do not regenerate the draw from a changed set of pilot files.

The topic-only pilot used 50 previously reviewed R6 passages. Haiku and
Sonnet received the same masked evidence and v3 codebook independently.
The proxy reference with actual v3 codes gives 38 and 41 correct parents
and 30 and 33 exact codes respectively. Nominal alpha was 0.8250 on
parents and 0.6078 on exact codes. Forty rows require review. The
reference-only claims table is local, has no inferred signs and supplies
no approved population anchors. Never use reference labels as model
outputs. No adjudicated T1 was promoted.

Before new bulk work the independent 100 must reach at least 90/100 on
sign and parent. Use at least 30 spot checks per batch and a separate
50-row human review before any held-out evaluation. Keep prior versions
and labels immutable.

## Stage 2 provisional outcomes

The independent 299-row topic reference supersedes the two failed machine
taggers on TRAIN. Rebuild with `python -m decode_predict.reference_labels`.
The labels-r6-topicv3 table drops two film clips and two imitated viewpoints.
The latter are a director talking about preparation and an imagined fan
anticipating a sequel. The remaining 295 signs are unchanged. Filter
eligible_r6 before the registered join to obtain 141 linked outcomes for
88 questions, of which 135 outcomes for 83 questions are publisher-labelled.
Only the question-side typed fields may enter a forecast. All answer_topic
fields and answer_target_changed are diagnostics. A target change may affect
how a sign should be interpreted. These provisional labels do not clear
the independent gold or held-out gates.
