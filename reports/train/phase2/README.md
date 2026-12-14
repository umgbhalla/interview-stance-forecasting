# Phase 2 TRAIN results

None of the four new model families showed a clear log-loss improvement over P3 on the four registered TRAIN folds. The ideal-point model had the lowest log loss among the new families. TabPFN had the lowest ECE overall. Both estimates had paired intervals that included zero on their respective measures. The [W_C primary](../../prereg/W_C.md) remains frozen P3 versus uniform.

## Rolling results

The validation set contains 327 stances on 149 questions across 26 appearances. The expanding prefixes start validation in 2011, 2013, 2016 and 2019. Each validation question has weight one, split equally among its eligible stances. The target is the probability of a negative stance given an eligible on-target stance.

| Model | Log loss | Brier | ECE | Log-loss change vs P3 (95% CI) |
|---|---:|---:|---:|---:|
| Uniform | 0.5984 | 0.2039 | 0.0549 | +0.0214 [-0.0104, +0.0538] |
| P3 | 0.5771 | 0.1941 | 0.0684 | 0.0000 [0.0000, 0.0000] |
| P11 | 0.5725 | 0.1923 | 0.0686 | -0.0046 [-0.0255, +0.0171] |
| P3 appearance cap | 0.5819 | 0.1966 | 0.0502 | +0.0048 [-0.0037, +0.0136] |
| P11 appearance cap | 0.5749 | 0.1936 | 0.0653 | -0.0022 [-0.0274, +0.0253] |
| P3 time decay | 0.5830 | 0.1971 | 0.0470 | +0.0059 [-0.0050, +0.0165] |
| P11 time decay | 0.5753 | 0.1935 | 0.0715 | -0.0018 [-0.0269, +0.0238] |
| P3 show effect | 0.5815 | 0.1959 | 0.0724 | +0.0044 [-0.0006, +0.0096] |
| P11 show effect | 0.5769 | 0.1939 | 0.0513 | -0.0002 [-0.0249, +0.0236] |
| P3 combined | 0.5897 | 0.2002 | 0.0569 | +0.0126 [-0.0044, +0.0298] |
| P11 combined | 0.5812 | 0.1962 | 0.0739 | +0.0041 [-0.0225, +0.0339] |
| TabPFN | 0.5796 | 0.1957 | 0.0307 | +0.0026 [-0.0301, +0.0378] |
| Question embeddings | 0.5881 | 0.1983 | 0.0858 | +0.0111 [-0.0317, +0.0544] |
| Gaussian process | 0.5968 | 0.2032 | 0.0728 | +0.0197 [-0.0116, +0.0528] |
| Ideal point | 0.5766 | 0.1940 | 0.0561 | -0.0005 [-0.0271, +0.0246] |

[Fold and pooled scores](scores.csv) include paired intervals versus P3 for all three metrics. Negative changes favor the model. ECE uses ten equal-width bins. The 95% percentile intervals use 1,000 paired resamples of whole appearances with seed 0. They condition on the fitted fold predictions and have no adjustment for multiple comparisons. Uniform, P3 and P11 match the saved TRAIN point metrics within 1e-12.

## Appearance, time and show

The appearance cap limits each fitting appearance to 10 question-equivalents. In each prefix the largest appearance starts at 54 questions. Time decay halves fitting weight every five years before the validation origin. The combined model applies both factors and adds the show intercept. The weighting variants keep their reduced total fitting weight.

The host/show random intercept has a zero-centered Gaussian prior with logit SD 0.5. It groups broadcasts by show, print interviews by outlet, and public hearings or panels by their named program or committee. Names come from the existing show map and frozen source manifests. All 41 TRAIN appearances have a group. For a show absent from the prefix, the prediction integrates the new show's prior uncertainty. Only 48 of 149 held-out questions on four of 26 appearances have a show seen in the fitting prefix. See [fold support](support.json).

Each adjustment increased pooled log loss relative to its own P3 or P11 baseline. Several adjustments had lower point losses on the final fold. The combined P11 reached 0.6493 versus 0.6677 for P3 there, on 19 questions in eight appearances. The sensitivity runs used one cap, one half-life and one prior scale.

## Model inputs

P3 retains its original topic and occasion inputs. P11 and all four new model families use host-coded invitation, tone and question type in addition to topic and occasion. These are pre-answer inputs. TabPFN, the Gaussian process and the ideal-point model also use calendar time.

- **TabPFN** uses the project's verified v2 checkpoint with tabpfn 10.3.0 on CPU. Eight reproducible stratified contexts each supply one binary label per fitting question, sampled from its observed negative fraction. Each context averages four estimators.
- **Question embeddings** uses the locally cached BGE-small-en-v1.5 encoder revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` on saved host wording. A weighted L2 logistic regression with C=1 fits the normalized 384-dimensional embeddings and one-hot host codes. It fits its categorical encoder inside each prefix.
- **Gaussian process** uses a Bernoulli logistic likelihood and a fixed kernel with a four-year squared-exponential length scale and interactions across categorical inputs. The kernel multiplies its nonconstant term by `exp(-0.5)` per categorical mismatch. It uses the repository's Laplace fit and predictive integration.
- **Ideal point** uses a one-subject Rasch specification. The chance of a negative stance depends on a time-varying latent point minus an item difficulty shared within each host topic, with unit discrimination and additive occasion and framing effects. The latent point follows a Gaussian walk with logit SD 0.2 per square root year. Hierarchical topic difficulties and the initial point have zero-centered priors. The single interviewee and sparse repeat items limit what this fit can identify.

## Framing mix in the published windows

The W_A/W_B comparison is retrospective and descriptive. Across all coded questions, the `none` question type rises from 23.1% in TRAIN to 52.0% in the published windows. The shift persists on the scoring cohorts, from 23.5% to 46.7%. Invitation and tone are closer by total variation distance. The joint framing distribution differs substantially in both cohorts. No later-window signs enter the run.

| Cohort | TRAIN questions | W_A/W_B questions | Invitation distance | Tone distance | Question-type distance | Joint distance |
|---|---:|---:|---:|---:|---:|---:|
| All coded | 347 | 173 | 0.053 | 0.050 | 0.290 | 0.386 |
| Scoring eligible | 336 | 90 | 0.086 | 0.036 | 0.232 | 0.377 |

Distances are half the sum of absolute share differences. [Framing counts and shares](framing-mix.csv) include each marginal level and joint combination.

## Reproduce

Use the pinned [public benchmark snapshot](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/tree/b2d16b103366440d39b893a1e745c9cb1946ac06) for `PUBLIC`. Use the original local TRAIN label-scale directory for `PACKETS` and the original derived subject directory containing `ingest-v2/freeze-01` for `METADATA`. The runner verifies the frozen input hashes. Use a fresh output directory. The checkpoint can be provided locally at `runs/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` and the encoder must be in the local Hugging Face cache for offline inference.

```sh
uv sync --locked --extra tabular
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TABPFN_DISABLE_TELEMETRY=1 \
  OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python scripts/phase2-train.py "$PUBLIC" "$PACKETS" "$METADATA" runs/phase2-new
```

Only aggregate results are written. Raw host text stays in the existing local TRAIN packets. Optional matrix factorisation and encoder fine-tuning remain open.
