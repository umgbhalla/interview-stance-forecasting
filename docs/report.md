# Can a host’s question help forecast Ben Affleck’s stance?

**A model using topic and occasion scored better than a fixed one-third probability on 90 questions from eight later appearances.** Average log loss fell from 0.6044 to 0.5811. The paired 95% interval for the difference barely excluded zero. The model’s calibration error was higher. These data offer limited evidence about a single interviewee under the conditions represented in the sample.

## What was forecast

For a new host question, suppose Ben Affleck expresses an identifiable stance on its target. What is the probability that the stance is negative? The other two signs, balanced and positive, count together for this binary outcome. A question without an eligible stance contributes to coverage counts only. The analysis cannot predict whether a stance will be expressed, what words Affleck will use or what he privately believes.

The [public dataset](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances) provides IDs, codes, signs, model parameters and aggregate results. It omits transcript text. The [benchmark guide](../reports/benchmark/README.md) explains how to submit one probability per question, reproduce the development folds and check the reference scores.

## From interviews to predictions

The project linked host questions to attributed answers in dated interview sources and grouped duplicate sources by appearance. An extractor proposed stances. Three blind verifiers voted on each proposal. At least two had to accept it, and a majority of accepting votes had to agree on the sign. Off-target, unresolved and excluded items were removed. Independent host-topic coders saw only host text. A third coder resolved disagreements. The occasion came from pre-answer metadata. Language models supplied annotations. The forecasters and scoring code were numerical.

The TRAIN release contains 670 eligible stances on 347 questions. The original host screen retained 654 stances on 336 questions in 41 appearances. At four rolling cutoffs (2011, 2013, 2016 and 2019), models trained on earlier appearances and forecast later ones. Validation covered 149 questions in 26 appearances. Each question carried one unit of weight divided equally among its eligible stances.

The [registered comparison](../reports/prereg/README.md) fixed two models before the later outcomes were opened. M0 was the simple policy selected by the one-standard-error rule on TRAIN. It gives each sign equal probability, so P(negative) is 1/3. M1, called P3 in the development tables, estimates negative probability from topic area, more specific topic, occasion and their interactions. It shares information across related groups so sparse categories can borrow strength. It had the lowest observed loss in the original TRAIN comparison. Its TRAIN advantage over the historical negative rate was uncertain.

## Registered result

Lower log loss is better. The difference subtracts M0 from M1. Only the pooled comparison determined the decision.

| Window | Questions | Appearances | M0 | M1 | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|
| W_A · 2025 from April 17 | 4 | 2 | .4343 | .3444 | −.0899 [−.1103, −.0286] |
| W_B · 2026 in the original registry | 86 | 6 | .6123 | .5921 | −.0202 [−.0940, −.0015] |
| Pooled | 90 | 8 | .6044 | .5811 | −.0233 [−.0929, −.0031] |

The [saved result](../reports/terminal/result.json) met the prespecified rule because the entire pooled interval was below zero. The 1,000 paired bootstrap draws resampled whole appearances, keeping related answers together. With just eight appearances the interval is coarse, and its upper limit is close to zero. W_B contributed 86 of 90 questions.

The Brier score improved from .2068 to .1988. Ten-bin expected calibration error rose from .0463 to .0923. The model’s probabilities therefore require caution. This absolute error metric cannot tell us the direction of miscalibration. The comparison establishes no advantage over every competing baseline.

## Coverage and measurement limits

Only 10 of 31 registered sources yielded pairs. Thirteen were unreadable and eight lacked a verified pairing. One appearance supplied 127 of 173 paired questions. Of those 173 questions, 62 had no proposed stance and another 21 had no eligible stance. The remaining 90 questions yielded 130 eligible stances. The [coverage ledger](../reports/terminal/coverage.md) documents these losses. The sample leans toward entertainment interviews and podcasts. None of the ten paired appearances was a hearing. Some caption attribution remains unverified.

The owner accepted a blind five-agent panel in place of a human hand-check for the original comparison. On 50 fresh TRAIN passages the extraction pipeline and panel agreed on stance presence in 48. Sign agreed on 116 of 118 matched claims. Negative precision was 38/41 and recall was 38/45. Only four panel references were neutral. This [model-based validation](../reports/paths/rolling/fresh-panel.md) cannot detect omissions shared by all coders. Errors in attribution, target or sign can affect both the training labels and measured performance.

## What further analyses showed

- **Wording.** On TRAIN, adding the direction invited by the question, tone and question type gave log loss .5725 versus .5771 for P3. The .0046 gain was smaller than one standard error (.0306). The fitted model estimated a 16.4 percentage-point higher probability for negative versus positive invitations (95% interval 7.8–25.6 points). Only one of 184 otherwise matching groups contained both kinds of invitation. The [framing estimate](../reports/train/framing/README.md) relies heavily on model assumptions and cannot establish causation.
- **Consistency.** The [cross-year analysis](../reports/train/retest/README.md) found 959 pairs with the same topic leaf and invitation. Three-way sign agreement was 63.2% versus 62.8% expected from the sign mix. Questions in a category can concern different claims. A genuine same-claim retest ceiling remains unknown.
- **Further looks at the same outcomes.** The [secondary boosted tree](../reports/secondary/p7/README.md) scored .5936 and the [exploratory item-response model](../reports/exploratory/p8/README.md) scored .5910. Both comparisons reused the original later interviews. Neither supplied independent confirmation.
- **Beyond one person.** A [separate Stance Point time split](../reports/stancepoint/README.md) evaluated 225 later person–recording–proposition units for 24 people. A person, proposition and time model had four-class log loss .6328 versus .8372 for a person-specific prior. Every proposition had appeared earlier. An item-only comparison left the size of the personalization benefit uncertain under equal-person weighting. This task used retrospective proposition mappings and a different target. It cannot validate the Affleck coefficients.

## A candidate for replication

A [source inventory](../reports/replication/README.md) identified Michael Moore as a candidate for a research replication. His filmmaking and policy interviews overlap with Affleck’s subject areas. The screen found 113 distinct question–answer pairs across 23 dates in nine active years, with 90 pairs outside the busiest date. These are candidate pairs from adjacent named turns. Attribution, replay duplication and source rights need review before use. Eligible stance yield is unknown.

## Related work

[Stance Point](https://getstancepoint.com/data) maps dated statements by named people to shared propositions. The [Supreme Court Forecasting Project](https://wusct.wustl.edu/forecast.php.html) and [Katz and colleagues](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0174698) forecast individual votes from case and historical information. [Mimir](https://huggingface.co/mdonigian/mimir-vote-predictor) incorporates vocal features, while [WWTD-2025](https://huggingface.co/datasets/LightningRodLabs/WWTD-2025) concerns events involving a public figure. [InterviewSim](https://arxiv.org/abs/2602.20294) evaluates simulated interview responses and [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) tests later survey responses. Here the unit is a host question to a named interviewee, and the outcome is the sign of an attributed stance in a later interview. This comparison is a bounded review.

## Next confirmation

[W_C](../reports/prereg/W_C.md) covers interviews after December 12, 2026. The first complete interview date reaching 60 eligible questions closes accrual. The primary comparison remains frozen P3 versus uniform. The [prospective addendum](../reports/prereg/W_C-addendum.md) specifies two separate secondary tests, the invitation association and whether a calibration fitted only on earlier out-of-fold predictions reduces loss. Neither changes the primary decision. No W_C outcome is reported here.
