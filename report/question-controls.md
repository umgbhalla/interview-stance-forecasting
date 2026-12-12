# C7 / C9 B3 / C11 · TRAIN only

Provisional v1 quote signs. Target-specific labels and human audit pending. No held-out estimates.
BGE question kNN (k=5) on earlier episodes. Brier for P(negative), one vote per question, 95% episode bootstrap intervals.
Seen requires a prior same-topic target with cosine ≥0.80. Unspecified targets stay separate.

| Track | Target | Questions | Episodes | B3 Brier |
|---|---|---:|---:|---|
| publisher | seen | 1 | 1 | 0.0133 (one episode) |
| publisher | unseen | 34 | 6 | 0.1230 [0.0689, 0.1690] |
| publisher | unresolved | 10 | 5 | 0.2064 [0.0881, 0.3414] |
| inclusive | seen | 1 | 1 | 0.0133 (one episode) |
| inclusive | unseen | 43 | 15 | 0.1395 [0.0840, 0.2052] |
| inclusive | unresolved | 10 | 5 | 0.2064 [0.0881, 0.3414] |

## Scrambled names

Changed 25 of 105 training questions. At least one tag changed on 13. Pilot only, source grades pending.
Same folds and k for both encodings. Negative paired delta favors tags and flags the placebo. Small samples cannot establish absence of leakage.

| Track | Sample | Questions | Episodes | BGE | Tags | Tags minus BGE |
|---|---|---:|---:|---|---|---|
| publisher | changed | 8 | 5 | 0.2134 [0.0213, 0.3001] | 0.1822 [0.0427, 0.2548] | -0.0312 [-0.0600, 0.0327] |
| publisher | all | 45 | 6 | 0.1374 [0.1096, 0.1702] | 0.1622 [0.1266, 0.2270] | 0.0248 [-0.0035, 0.0692] |
| inclusive | changed | 9 | 6 | 0.1977 [0.0298, 0.2831] | 0.1646 [0.0320, 0.2354] | -0.0331 [-0.0605, 0.0191] |
| inclusive | all | 54 | 15 | 0.1365 [0.1032, 0.1755] | 0.1549 [0.1137, 0.2155] | 0.0184 [-0.0086, 0.0579] |

## Decision

Keep the tags out of model selection. The changed-name subset flags the
placebo on both tracks. Both paired intervals include zero. The contrasts
over all questions include unchanged texts and cannot clear this flag.
The seen slice has one question, so it cannot support a generalization claim.
The original host target pilot independently passed only 23/30 target checks.

The C4 target-directed extraction pilot stopped at 5/30 emitted labels
(three positive, one mixed and one negative). It abstained on 13 quotes
without a supported stance, eight unresolved targets and four different
targets. These are machine dispositions. No claim of accuracy or recall is
possible. The quote-only evidence can omit context needed to resolve the
target. No revised labels entered the score table.

## Reproduction

The two tracks replayed all 85 and 96 B3 source probabilities exactly from
the earlier TRAIN report. The same five-neighbor code compares BGE to
one-hot vectors over the five closed fields, with a half vote per sign.
Each prior question gets one vote across its quotes. Each validation
question also has unit weight. Intervals resample whole validation episodes
1,000 times and keep the methods paired.

The placebo replaces role tokens with deterministic fictitious identifiers
per question and role after checking the configured subject and host aliases.
It tests sensitivity to identity tokens. It cannot recover distinctions
lost in the original generic PERSON mask. Existing receipt-checked tags
are retained for unchanged inputs. The intervention covers every changed
question. The publisher and inclusive results share records.

Run from the checkout with the local pilot artifacts and frozen inputs.

```sh
HF_HUB_OFFLINE=1 python -m decode_predict.question_slices configs/ben-affleck.yaml runs/question-controls
```

The two original pilot commands used `python -m decode_predict.question_controls`
with the same subject followed by `placebo 1` or `labels 1`. These are
pilot-only commands. Keep raw outputs and abstention reasons under
`data/raw/ben-affleck/pilot`. Grade sheets and hashes stay in `runs/pilot`.
Neither pilot has approval for bulk use.

## C6 item pilot

`python -m decode_predict.item_links configs/ben-affleck.yaml` consumes
the separate TRAIN host_inputs_v3.parquet contract. It draws 60 questions
within episode and attribution strata, records inclusion probabilities,
and keeps text and proposals under data/raw. Excluded, unresolved and
religion-review items do not enter this draw. The resolved host question
supplies the R4 cues. The v3 code supplies the layer, parent and topic.
The five nearest distinct items are ranked by their stronger framing.
Both framings are verified independently in seeded order. Reversed polarity
is normalized before comparing decisions. No model grades its own output.

Use independent source grades for all 60, including missed links.
`calibrate` stops unless precision reaches 95%, the two-sided Wilson
lower bound reaches 90%, recall reaches 90% and review covers at most 20%.
Even 30 correct out of 30 accepts cannot pass the Wilson gate. Freeze the
bands before using them. Draw a seeded 10% audit rounded up with `audit`.
Human wording approval is required before adding proposed bank items.

The ten seed rows in configs/item_anchors.csv follow research/qa_pairing_spec.md
§1.2. Reference distributions retain native order and percentages.
No supplied distribution supports an exact B0 match. The four same-item
rows require microdata, date checks and sign mapping. Construct matches
stay out of population_links. The ten positive framings retrieved their
own item first in an offline BGE smoke test. Real thresholds, the v3
placebo and a human audit remain pending.
