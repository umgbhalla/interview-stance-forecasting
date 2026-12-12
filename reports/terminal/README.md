# Ben Affleck · registered terminal comparison

**M1 met the registered criterion for lower pooled log loss.** The
hierarchical topic-by-occasion model scored 0.581090 against the uniform
baseline's 0.604424. The paired difference was −0.023334, with a 95%
appearance-bootstrap interval of −0.092924 to −0.003124. The upper bound
is below zero. M1 also lowered the Brier score, but its pooled expected
calibration error (ECE) was higher.

This result concerns the probability of a negative sign conditional on
an eligible on-target stance. It does not establish how often Ben Affleck
expresses a stance or whether the extraction process detects every stance.

## How much weight to give the result

- **Only eight appearances contributed.** Questions from the same
  appearance can be correlated. Resampling eight clusters gives a coarse
  interval, even with 1,000 draws. Its upper bound of −0.003124 is close
  to zero. The result clears the registered threshold narrowly.
- **W_A contains four scored questions from two appearances.** W_B
  supplies 86 of 90 questions. The pooled result mostly describes W_B.
- **Calibration worsened.** P3's pooled ECE was 0.0923, about twice
  the baseline's 0.0463. Treat its probability estimates cautiously.
  Overconfidence is a concern, but ECE measures absolute errors and
  cannot establish their direction. The registered comparison measured
  probability scores. It did not test ranking accuracy.
- **The sample leans toward entertainment and podcasts.** Among the
  [ten paired appearances](../../configs/terminal-occasions.csv), six
  were entertainment news, junkets or late-night shows, two were podcasts,
  one was a print interview and one was a talk show. None was a hearing.
  The result cannot establish how the model performs in hearings.
- **21 of 31 registered sources were unpaired.** Thirteen were unreadable
  and eight lacked a verified question–answer pair. One appearance
  supplied 127 of the 173 paired questions. Even among paired
  questions, 83 of 173 had no eligible stance. The comparison cannot
  establish performance for those missing sources and questions.

## Primary outcome

| Window | M0 log loss | M1 log loss | M1 − M0 | Paired 95% interval |
|---|---:|---:|---:|---:|
| W_A · Apr 17–Dec 31, 2025 | 0.434346 | 0.344438 | −0.089908 | [−0.110341, −0.028611] |
| W_B · 2026 onward in freeze-01 | 0.612335 | 0.592097 | −0.020238 | [−0.093991, −0.001472] |
| Pooled | 0.604424 | 0.581090 | −0.023334 | [−0.092924, −0.003124] |

Only the pooled comparison determines the decision. Each question has
unit weight divided equally among its eligible stances. The pooled
estimate uses all contributing rows together. Each of 1,000 bootstrap
draws resamples whole appearances with replacement using seed 0, with
identical multiplicities for both models. The intervals are percentile
intervals. Only eight appearances contributed, including just two in W_A.
Interpret the window estimates descriptively. W_B supplies 86 of the 90
scored questions.

## Secondary outcomes

| Window | M0 Brier | M1 Brier | M0 ECE | M1 ECE |
|---|---:|---:|---:|---:|
| W_A | 0.125000 | 0.088280 | 0.291667 | 0.205345 |
| W_B | 0.210594 | 0.203932 | 0.034884 | 0.094381 |
| Pooled | 0.206790 | 0.198792 | 0.046296 | 0.092336 |

ECE uses ten equal-width probability bins. Lower values are better for
both secondary outcomes. Neither changes the primary decision.

## Coverage

The [coverage report](coverage.md) and [window counts](coverage.csv)
trace source availability, attribution and eligibility. A source can
supply a question–answer pair without contributing a scored stance.

| Count | W_A | W_B | Total |
|---|---:|---:|---:|
| Registered sources | 8 | 23 | 31 |
| Unpaired sources | 5 | 16 | 21 |
| Paired episodes | 3 | 7 | 10 |
| Contributing appearances | 2 | 6 | 8 |
| Paired questions | 5 | 168 | 173 |
| Questions with no proposals | 1 | 61 | 62 |
| Questions with proposals but none eligible | 0 | 21 | 21 |
| Scored questions | 4 | 86 | 90 |
| Scored questions with missing host topic | 0 | 25 | 25 |
| Proposed stances | 14 | 154 | 168 |
| Excluded stances | 3 | 35 | 38 |
| Eligible strong stances | 9 | 105 | 114 |
| Eligible weak stances | 2 | 14 | 16 |
| Eligible stances | 11 | 119 | 130 |

The frozen verifier ledger (#5397) assigns mutually exclusive reasons.
W_A excluded one rejected and two off-target proposals. W_B excluded
18 rejected, one unresolved, 12 off-target and four X-coded proposals.
No N01 proposal was excluded in either window. Missing signs were never
treated as neutral. Host X/N codes used the registered missing category.
The coverage counts include questions with no eligible evidence so those
omissions are visible. Caption attribution remains unverified.

## How the models were selected

The task was to forecast the sign of Ben Affleck’s stance toward the
host question’s target. M0 assigns one third to each of three signs.
M1 (P3) estimates the probability of a negative sign by partially pooling
information across related topics and occasions. Both models used
the same TRAIN evidence. They received no updates between windows.

The four TRAIN comparisons used expanding prefixes with cutoffs in 2011,
2013, 2016 and 2019. Each model predicted only subsequent appearances.
The table gives pooled log loss on the same 149 validation questions
from 26 appearances. Lower is better.

| TRAIN path | Original topic coverage | Expanded host topics |
|---|---:|---:|
| Uniform | 0.5984 | 0.5984 |
| Training prior | 0.5963 | 0.5963 |
| Persistence | 0.5875 | 0.6036 |
| P1 · earlier-question kNN | 0.5875 | 0.6030 |
| P2 · regularized logistic | 0.5971 | 0.5934 |
| P3 · hierarchical topic × occasion | 0.5899 | 0.5771 |
| P4 · topic drift | 0.5880 | 0.5879 |
| P6 · weighted blend | 0.5914 | 0.5816 |
| Nested selection | 0.5984 | 0.5960 |

The [original TRAIN run](../paths/train-v1/README.md), sometimes called
the no-topic baseline, had usable topics for 33 questions and none for
116. It was a partial-coverage comparison. The [expanded TRAIN
scoreboard](../paths/host-topics/README.md) used topics coded from host
text alone for 145 questions. P3 improved by 0.0128 in pooled loss.
The paired interval for the change was −0.0334 to +0.0057. The TRAIN
evidence alone did not establish an improvement. The peer model P5
lacked verified shared items. The [topic-resolution sensitivity
analysis](../paths/topic-resolution/README.md) used different eligibility
and did not determine the registered fit.

Refitting the one-standard-error policy on all TRAIN selected uniform.
P3 had the lowest pooled loss with expanded topics and was registered
as the sole challenger. The terminal comparison tests P3 against uniform
only. The other TRAIN paths were never evaluated on the terminal windows.

## Reliability of the stance labels

The [V1 labeller](../../docs/labels-v1.md) used Opus to propose stances
and three blind Sonnet votes to verify them. At least two affirmative
votes were required, with a majority sign among affirmative votes.
Language models supplied transformations and labels. The forecasting
models and scoring procedure used deterministic code without an LLM judge.

A [five-agent panel](../paths/rolling/fresh-panel.md) reviewed a blinded
union of proposed claims from 50 fresh TRAIN passages. It retained 138 of
145 items. Presence agreed on 48 of 50 passages (Cohen’s κ = 0.8645).
V1 matched the panel sign on **116 of 118 matched claims (98.3%)**.
That percentage conditions on a match. The class results below include
missed and extra claims.

| Sign | Precision | Recall |
|---|---:|---:|
| Negative | 38/41 (92.7%) | 38/45 (84.4%) |
| Neutral | 2/4 (50.0%) | 2/4 (50.0%) |
| Positive | 76/77 (98.7%) | 76/89 (85.4%) |

The [validation matrix](../labels-v1-fresh.json) contains only four
neutral references. The panel could not detect stances missed by all
coders. Its sample excluded legacy turns and unverified captions.
Human agreement remains unmeasured.

## Execution record

The [registration](../prereg/README.md) at e989bb5, tree
`e765840fd46e9925670c0759b24f7e7b50491612`, governed this single run.
Owner authorization #5423 explicitly substituted the fresh-50 five-agent
panel validation (#5252) for the human hand-check. Panel sign agreement
was 116/118 on matched stances. This was proxy validation.

The TRAIN receipt matched the registered state before forecasting.
M0 assigned 1/3 throughout. M1 used P3 from b8c9900 with no updating
between windows. Forecasts preceded outcome access. The runner verified
the pairing ledger, episode crosswalk, occasion, host-topic and outcome
hashes, eligibility totals and alignment. The approval post number was
bound at runtime for this invocation. No evaluator, model, registration
or decision-rule files were changed. No additional comparison was made.

The single evaluation is consumed. Use these saved outputs for reporting.
The aggregate [result](result.json) and [input receipt](inputs.json)
are byte-for-byte copies of the runner outputs. Counts of registered
sources and paired episodes come from #5355. The board result is #5425.

| File | SHA256 |
|---|---|
| result.json | `43ace5a381ffe1f06039fec4b1e4c2e9d24d90760df9596f3bfa7d4d2dcf14b5` |
| inputs.json | `b7ebb818335fca3ed1dc73001990c04ba6eaff7066bbfd395e61f0e0102ca10d` |
