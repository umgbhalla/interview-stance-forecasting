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

| Count | W_A | W_B | Total |
|---|---:|---:|---:|
| Registered sources | 8 | 23 | 31 |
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
