# Ben Affleck · rolling TRAIN forecasts

The one-standard-error rule chose the uniform floor in all four full-data
windows. Its P(negative) was always one third. Pooled log loss was **0.5984**
(95% episode interval 0.5559–0.6434). No challenger reliably improved on
persistence. The paired kNN minus persistence difference was −0.000023
(−0.0484 to +0.0533). kNN had the lowest loss in window 3 and the highest
in window 4. These are outer forecasts. No model is promoted from this run.

## Cohort

The final #5239 release has 670 eligible stances on 347 questions. Host
screening (#4709 and X/N references) removed 16 stances on 11 questions.
The full run has 654 stances on 336 questions, 41 appearances and 40 dates.
The 2011, 2013, 2016 and 2019 origins yield 86, 145, 50 and 46 validation
stances respectively. The remaining 327 stances precede the first origin.
Each question contributes a total weight of one across its eligible signs.
Scores estimate the probability of a negative sign conditional on a
verified on-target stance. Presence errors and selection bias remain possible.

The full run combines attribution methods and media as a descriptive check.
Comparability across media is unverified. Only publisher talk reached eight
dates within a single stratum. Its selected policy scored 0.6127
(0.5372–0.7191) on 97 stances across 52 questions and five appearances.
See support.csv for every stratum. W_A and W_B remain sealed.

## Scoreboards

W1–W4 are forward log losses. Lower is better. Pooled scores use all outer
predictions together. Intervals use 1,000 paired draws over appearances,
with a second tour bootstrap in scores.csv. ECE uses ten equal-width bins.
P5 has zero confirmed shared items against 30 required. No verified repeat
pairs are available to estimate a ceiling share.

### Full sample

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.5555 | 0.6269 | 0.4875 | 0.6920 | 0.5875 | 0.5315–0.6469 | 0.1995 | 0.0233 |
| P0.prior | 0.5801 | 0.6203 | 0.5203 | 0.6777 | 0.5963 | 0.5475–0.6470 | 0.2029 | 0.0388 |
| P0.uniform | 0.5817 | 0.6213 | 0.5322 | 0.6687 | 0.5984 | 0.5559–0.6434 | 0.2039 | 0.0549 |
| P1 | 0.5681 | 0.6092 | 0.4109 | 0.8468 | 0.5875 | 0.4980–0.6831 | 0.1976 | 0.0418 |
| P2 | 0.5837 | 0.6218 | 0.5081 | 0.6916 | 0.5971 | 0.5452–0.6516 | 0.2033 | 0.0569 |
| P3 | 0.5819 | 0.6249 | 0.4809 | 0.6732 | 0.5899 | 0.5355–0.6447 | 0.2005 | 0.0539 |
| P4 | 0.5736 | 0.6159 | 0.4923 | 0.6860 | 0.5880 | 0.5352–0.6432 | 0.1993 | 0.0480 |
| P5 | — | — | — | — | unavailable | — | — | — |
| P6 | 0.5819 | 0.6269 | 0.4556 | 0.7200 | 0.5914 | 0.5253–0.6573 | 0.2013 | 0.0315 |
| selected | 0.5817 | 0.6213 | 0.5322 | 0.6687 | 0.5984 | 0.5559–0.6434 | 0.2039 | 0.0549 |

### Refit on questions with host references

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.4932 | 0.8810 | 0.3801 | 0.9473 | 0.5653 | 0.4341–0.8244 | 0.1898 | 0.0492 |
| P0.prior | 0.5188 | 0.8635 | 0.4304 | 0.8445 | 0.5822 | 0.4697–0.8164 | 0.1960 | 0.0129 |
| P0.uniform | 0.5521 | 0.7570 | 0.4895 | 0.7520 | 0.5868 | 0.5169–0.7302 | 0.1983 | 0.0717 |
| P1 | 0.5526 | 0.7080 | 0.3624 | 1.0703 | 0.5535 | 0.4242–0.7585 | 0.1834 | 0.0569 |
| P2 | 0.5175 | 0.8766 | 0.4280 | 0.8387 | 0.5833 | 0.4684–0.8207 | 0.1963 | 0.0173 |
| P3 | 0.4914 | 0.7553 | 0.3901 | 0.8156 | 0.5333 | 0.4355–0.6992 | 0.1757 | 0.0389 |
| P4 | 0.5003 | 0.7293 | 0.4088 | 0.8480 | 0.5395 | 0.4514–0.6941 | 0.1770 | 0.1122 |
| P5 | — | — | — | — | unavailable | — | — | — |
| P6 | 0.4932 | 0.8810 | 0.3850 | 0.8852 | 0.5632 | 0.4349–0.8188 | 0.1893 | 0.0861 |
| selected | 0.5521 | 0.8635 | 0.4895 | 0.8445 | 0.6150 | 0.5229–0.8160 | 0.2097 | 0.1915 |

### Strong-only refit

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.5457 | 0.6169 | 0.4942 | 0.7365 | 0.5887 | 0.5361–0.6505 | 0.1999 | 0.0443 |
| P0.prior | 0.5687 | 0.6092 | 0.5279 | 0.7215 | 0.5964 | 0.5482–0.6518 | 0.2030 | 0.0711 |
| P0.uniform | 0.5700 | 0.6115 | 0.5409 | 0.7039 | 0.5981 | 0.5568–0.6466 | 0.2037 | 0.0555 |
| P1 | 0.5353 | 0.5923 | 0.4319 | 0.8807 | 0.5813 | 0.5007–0.6848 | 0.1948 | 0.0869 |
| P2 | 0.5751 | 0.6081 | 0.5164 | 0.7425 | 0.5979 | 0.5466–0.6570 | 0.2036 | 0.0700 |
| P3 | 0.5792 | 0.6131 | 0.4917 | 0.7089 | 0.5917 | 0.5455–0.6457 | 0.2013 | 0.0556 |
| P4 | 0.5702 | 0.6029 | 0.4985 | 0.7287 | 0.5891 | 0.5378–0.6489 | 0.1998 | 0.0433 |
| P5 | — | — | — | — | unavailable | — | — | — |
| P6 | 0.5584 | 0.5923 | 0.4791 | 0.7440 | 0.5797 | 0.5186–0.6475 | 0.1963 | 0.0422 |
| selected | 0.5700 | 0.6115 | 0.5409 | 0.7039 | 0.5981 | 0.5568–0.6466 | 0.2037 | 0.0555 |

### Publisher talk

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | — | 0.6520 | 0.4611 | 0.7643 | 0.6010 | 0.4707–0.7527 | 0.2064 | 0.0432 |
| P0.prior | — | 0.6435 | 0.5080 | 0.7643 | 0.6129 | 0.5136–0.7527 | 0.2108 | 0.0163 |
| P0.uniform | — | 0.6365 | 0.5338 | 0.7240 | 0.6127 | 0.5372–0.7191 | 0.2108 | 0.0343 |
| P1 | — | 0.7311 | 0.4307 | 0.9644 | 0.6586 | 0.4707–0.8847 | 0.2247 | 0.1188 |
| P2 | — | 0.6484 | 0.5094 | 0.7572 | 0.6150 | 0.5152–0.7496 | 0.2116 | 0.0552 |
| P3 | — | 0.6450 | 0.4639 | 0.7010 | 0.5899 | 0.4732–0.7065 | 0.2010 | 0.0752 |
| P4 | — | 0.6499 | 0.4964 | 0.7310 | 0.6077 | 0.5023–0.7326 | 0.2086 | 0.0116 |
| P5 | — | — | — | — | unavailable | — | — | — |
| P6 | — | 0.6520 | 0.4611 | 0.7643 | 0.6010 | 0.4707–0.7527 | 0.2064 | 0.0432 |
| selected | — | 0.6365 | 0.5338 | 0.7240 | 0.6127 | 0.5372–0.7191 | 0.2108 | 0.0343 |

## Sensitivity and cold start

The reference-only run scored 33 questions from eight appearances. Its
third window has only one appearance, so no episode interval is available
for that window. Strong-only refitting used 632 stances. The selected
policy scored 0.5981 on 316 validation stances, identical to restricting
the original selected forecasts to strong labels. The 11 weak validation
stances gave 0.6575 (0.4632–0.8907). These are small, different samples.

| Earlier questions on the same leaf | Validation questions | Selected log loss |
|---|---:|---:|
| 0 | 10 | 0.7174 |
| 1–2 | 11 | 0.5315 |
| 3–4 | 3 | 0.5903 |
| 5+ | 9 | 0.5082 |
| Unknown topic | 116 | 0.6018 |

Cold-start counts use distinct questions in the fit prefix. Most validation
questions lack a reference. All questions use original host wording with
offline BGE-small-en-v1.5. Missing topics have no retrieval bonus and
persistence uses the prefix prior. P2–P4 encode a missing category with
no separate leaf effect. No answer topic enters the predictors.
The selected policy gives equal confidence to every question. Its risk
at 80% coverage (0.2950) and AURC (0.3106) depend on question-ID tie
breaking. They provide no evidence of useful confidence ranking.

## Replay

Run from the project root with the pinned #4901 host parquet and #4709
membership CSV installed. SCALE is the private label-scale directory.
OCCASION is the #5250 parquet. Use a new output directory.

```sh
HF_HUB_OFFLINE=1 uv run --offline --locked python scripts/run-v1.py \
  --scale "$SCALE" --occasion "$OCCASION" --out runs/paths/train-v1
```

The manifest pins inputs, configs, code and outputs. Predictions and
risk curves regenerate locally. The aggregate tables contain no transcripts.
See decisions.json for nested choices, paired.csv for episode differences
against persistence and cold.csv for every path and cohort.
