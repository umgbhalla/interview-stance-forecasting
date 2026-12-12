# decode-predict: literature review (2026-12-12)

Scope: predict a public person's stance SIGN (neg/0/pos; P(neg) primary) on questions in later, held-out interviews,
from earlier interviews, with a non-LLM predictor (plan: runs/design-review-20261212.md). PDFs are in
research/papers/ (gitignored). Every file below was downloaded as application/pdf and its title checked against
the first page with pdftotext.

## 1. Stance detection and target-dependent stance

**[1] AlDayel, A. & Magdy, W. (2021). Stance detection on social media: State of the art and trends.** Information
Processing & Management 58(4). https://arxiv.org/abs/2006.03644 . File: aldayel_magdy2021_stance_survey.pdf
- Survey of task definitions (target-specific, multi-target, cross-target), features and models. It separates
  *expressed* stance (from the text) from *predicted* stance (inferring a user's stance before they post, from their
  past behaviour and network).
- For us: **agree/add.** Our task is *stance prediction*, not detection. The labels come from detection on the
  answers; the predictor must see only the question and the past. The survey's split gives us the vocabulary for
  the pre-registration, and it notes that past-behaviour features dominate in prediction work.

**[2] Mohammad, S. M., Kiritchenko, S., Sobhani, P., Zhu, X. & Cherry, C. (2016). SemEval-2016 Task 6: Detecting
Stance in Tweets.** SemEval 2016. https://aclanthology.org/S16-1003/ . File: mohammad2016_semeval_stance.pdf
- Defines stance as favour/against/neither *toward a given target*, which may not be named in the text. Best
  F = 67.8 supervised (Task A) and 56.3 for an unseen target (Task B). Systems fail most when the text expresses an
  opinion about a *different* entity than the target.
- For us: **challenge.** Our sign label must be relative to the *question's target*, not to the general tone of
  the answer. Affleck being warm about a colleague while criticising the press is the classic SemEval failure.
  The label schema and the audit must say "stance toward the target of the host's question", and the audit should
  count target-mismatch errors separately.

**[3] Allaway, E. & McKeown, K. (2020). Zero-Shot Stance Detection: A Dataset and Model using Generalized Topic
Representations (VAST).** EMNLP 2020. https://arxiv.org/abs/2010.03640 . File: allaway2020_vast_zeroshot_stance.pdf
- Thousands of topics with few or no examples each. The model clusters topic embeddings into generalized topics
  and conditions on the cluster, which helps on unseen topics.
- For us: **add.** Held-out is mostly 2025-26 film promos, whose topics are scarce in training. Hand-made topics
  will be sparse. Use *embedding clusters of question targets* (BGE, fixed k chosen in CV) as the unit of
  shrinkage, with the hand topic as a coarser parent level.

## 2. Predicting an individual's opinions (user modelling, persona/digital twins)

**[4] Hwang, E., Majumder, B. P. & Tandon, N. (2023). Aligning Language Models to User Opinions.** Findings of
EMNLP 2023. https://arxiv.org/abs/2305.14929 . File: hwang2023_aligning_user_opinions.pdf
- Pew ATP survey respondents. A user's demographics and ideology are poor predictors of their opinions. Retrieving
  the user's *most relevant past opinions* to the new question gives the largest gain (up to +7 accuracy points).
- For us: **agree.** This is the strongest outside support for our BGE kNN feature: retrieve the most similar
  EARLIER questions and use the sign of the answers to them. It also argues against identity- or topic-level
  priors alone, which matches finding 1 (topic AUC about 0.55). Contrast row only: their predictor is an LLM.

**[5] Park, J. S., Zou, C. Q., Shaw, A., Hill, B. M., Cai, C., Morris, M. R., Willer, R., Liang, P. & Bernstein,
M. S. (2024; revised as "AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion").
Generative Agent Simulations of 1,000 People.** https://arxiv.org/abs/2411.10109 . File: park2024_generative_agents_1000.pdf
- 2-hour interviews with 1,052 people. GSS accuracy: demographic prompt 60.4%, interview 69.4%, interview plus
  survey 72.8%, against a 79.5% two-week test-retest ceiling. Simulations compress variance and over-sort
  ideologically.
- For us: **add (ceiling and contrast).** (a) Report a *self-consistency ceiling*: how often the same person gives
  the same sign to a near-duplicate question. Our 0.45-0.46 same-topic agreement says the ceiling is low.
  (b) LLM twins are the right reference rows. Expect them to be over-confident and low-variance, so compare them
  on calibration as well as accuracy.

**[6] Toubia, O. et al. (2025). Twin-2K-500: A dataset for building digital twins of over 2,000 people based on
their answers to over 500 questions.** https://arxiv.org/abs/2505.17479 . File: toubia2025_twin2k500.pdf
- 2,058 people, 500 questions over four waves. Wave 4 repeats earlier items to give a test-retest baseline, and
  twins are scored against it. Fixed holdout split published.
- For us: **agree.** Same design principle as ours: a fixed, frozen holdout scored once against a retest
  ceiling. It supports naming the evaluation split in the pre-registration and never moving it.

**[7] Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C. & Wingate, D. (2023). Out of One, Many:
Using Language Models to Simulate Human Samples.** Political Analysis 31(3). https://arxiv.org/abs/2209.06899 .
File: argyle2022_out_of_one_many.pdf
- GPT-3 conditioned on demographic backstories reproduces *subgroup distributions* in ANES ("algorithmic
  fidelity").
- For us: **contrast.** It shows group-level fidelity, not individual prediction. It is not evidence that an LLM
  twin of one person predicts that person. It also warns that an LLM has priors about public figures, which bears
  on the leakage point under [20].

## 3. Ideal-point and latent-position models

**[8] Martin, A. D. & Quinn, K. M. (2002). Dynamic Ideal Point Estimation via Markov Chain Monte Carlo for the
U.S. Supreme Court, 1953-1999.** Political Analysis 10(2). Author copy:
https://static1.squarespace.com/static/60188505fb790b33c3d33a61/t/605061de7701a065a2751a0a/1615880670924/MartinQuinn.pdf .
File: martin_quinn2002_dynamic_ideal_points.pdf
- Bayesian dynamic IRT: each justice's ideal point follows a random walk across terms. Case parameters are
  item difficulty and discrimination. Many justices drift. Dynamic scores beat static ones.
- For us: **challenge/replace.** Our "time-decayed base rate" is an ad hoc random walk. A Martin-Quinn-style
  random-walk intercept by period (year or era), estimated jointly with question effects, is the principled
  version. Its innovation variance is fit from the data, not set by hand. This directly targets finding 6, where
  the negative share falls from 28% to 5%.

**[9] Gerrish, S. M. & Blei, D. M. (2011). Predicting Legislative Roll Calls from Text.** ICML 2011.
http://www.cs.columbia.edu/~blei/papers/GerrishBlei2011.pdf . File: gerrish2011_rollcalls_from_text.pdf
- Ideal-point model in which the parameters of a NEW bill are regressed on its text, so votes on unseen bills
  can be predicted cold. Evaluated by held-out predictive log-likelihood against a "yea" baseline.
- For us: **agree, strongly.** This is our problem: a person (legislator) times question (bill) model, where the
  item parameters come from the question text. It justifies "question-only features" and log-loss against a
  majority/base-rate baseline. A one-person version reduces to logistic regression with question features plus a
  person-period intercept.

**[10] Lauderdale, B. E. & Herzog, A. (2016). Measuring Political Positions from Legislative Speech (Wordshoal).**
Political Analysis 24(3). https://benjaminlauderdale.net/files/papers/2016LauderdaleHerzogPA.pdf .
File: lauderdale_herzog2016_wordshoal.pdf
- Fits Wordfish *within each debate* first, then pools the debate-specific positions in a hierarchical factor
  model. A position is only comparable inside its context.
- For us: **add.** Episode and format (political talk show vs film promo) shift how negativity is expressed.
  Model an *episode random effect* and a format effect rather than treating records as exchangeable. This is the
  modelling counterpart of the cluster bootstrap.

**[11] Vafa, K., Naidu, S. & Blei, D. M. (2020). Text-Based Ideal Points.** ACL 2020.
https://arxiv.org/abs/2005.04232 . File: vafa2020_text_based_ideal_points.pdf
- An unsupervised topic model that places authors on a latent axis from their text alone, recovering vote-based
  ideal points.
- For us: **limited/rule-out.** It needs many authors to identify an axis. With one subject it has nothing to
  scale against. Keep it only as background. Do not build a scaling model for n = 1.

## 4. Question-conditioned response prediction

**[12] Kim, J. & Lee, B. (2023, rev. 2026). AI-Augmented Surveys: Leveraging Large Language Models and Surveys for
Opinion Prediction.** https://arxiv.org/abs/2305.09620 . File: kim2023_ai_augmented_surveys.pdf
- GSS 1972-2021. Question, respondent and period embeddings feed a response model. It is strong at retrodiction
  (a known question in a missing year), but performance is "modest" for *unasked* questions. Evaluation uses AUC,
  with questions held out by fold.
- For us: **challenge.** Questions about entirely new targets (held-out film promos) are the "unasked opinion"
  case, where even large models are weak. Report held-out results split by whether the question's target cluster
  was seen before. The question-embedding plus period structure matches [8]/[9].

## 5. Evaluation under small n and clustering

**[13] Gneiting, T. & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation.** JASA
102(477). https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf .
File: gneiting2007_scoring_rules.pdf
- Log and quadratic (Brier) scores are strictly proper, so an honest forecaster maximises them. Accuracy, F1 and
  thresholded metrics are not proper.
- For us: **agree.** It supports log-loss/Brier skill as primary and F1 as secondary. Add: with a held-out neg
  rate near 5%, log-loss is dominated by a few negatives and is unbounded. Pre-register a probability floor
  (e.g. clip to [0.01, 0.99]) and report Brier as a co-primary because it is bounded.

**[14] Bates, S., Hastie, T. & Tibshirani, R. (2024). Cross-validation: what does it estimate and how well does it
do it?** JASA. https://arxiv.org/abs/2104.00673 . File: bates2021_cv_what_estimates.pdf
- CV estimates the error of the *procedure* averaged over training sets, not of the fitted model. Naive CV
  intervals under-cover because fold errors are correlated. Nested CV gives a better variance estimate.
- For us: **add.** Our expanding-window CV intervals will be too narrow even with episode grouping. Use the
  episode cluster bootstrap of per-record OUT-OF-FOLD losses (not fold means), and call the CV number a
  "procedure" estimate in the report.

**[15] Cawley, G. C. & Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias
in Performance Evaluation.** JMLR 11. https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf .
File: cawley2010_overfitting_model_selection.pdf
- The variance of the selection criterion causes over-fitting *in model selection*. The resulting bias is often
  as large as the differences between algorithms. Unbiased performance estimates need nested selection.
- For us: **agree (finding 7).** Our 14 twins x 2 tracks x 6 reruns is the textbook case. Keep the grid tiny,
  report the OUTER nested score, use the 1-SE rule, and never report the inner winner's CV score as performance.

**[16] Card, D., Henderson, P., Khandelwal, U., Jia, R., Mahowald, K. & Jurafsky, D. (2020). With Little Power
Comes Great Responsibility.** EMNLP 2020. https://arxiv.org/abs/2010.06595 . File: card2020_little_power.pdf
- Most NLP comparisons on small test sets are underpowered. Significant results from underpowered tests
  overestimate the effect (winner's curse).
- For us: **challenge.** Ten held-out episodes, with perhaps a handful of negatives, will almost certainly be
  underpowered for a Brier-skill difference of the size we see in CV. Run a simulation power analysis BEFORE the
  held-out step and put the minimum detectable effect in the pre-registration. If the power is low, the
  held-out score is a sanity check, not a verdict.

**[17] Geifman, Y. & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks.** NeurIPS 2017.
https://arxiv.org/abs/1705.08500 . File: geifman2017_selective_classification.pdf
- Choose the confidence threshold to guarantee a target risk with high probability, then report risk against
  coverage.
- For us: **add.** A single tau "at 80% coverage" from about 350 clustered records is noisy. Report the
  risk-coverage curve and its area (AURC) from the out-of-fold predictions. Pre-register tau as a coverage target,
  not as a raw probability, because the base rate shifts between train and held-out.

## 6. LLM-as-annotator reliability

**[18] Gilardi, F., Alizadeh, M. & Kubli, M. (2023). ChatGPT outperforms crowd-workers for text-annotation tasks.**
PNAS 120(30). https://arxiv.org/abs/2303.15056 . File: gilardi2023_chatgpt_annotation.pdf
- On 6,183 tweets and news items, zero-shot ChatGPT beat MTurk by about 25 points on average, including on stance.
  Its intercoder agreement exceeds that of trained annotators.
- For us: **agree, with care.** It supports LLM sign labels. But high *agreement* between runs is not accuracy.
  Our Haiku-Sonnet 98% sign agreement is two correlated models, so the human audit stays the gate.

**[19] Egami, N., Hinck, M., Stewart, B. M. & Wei, H. (2023). Using Imperfect Surrogates for Downstream Inference:
Design-based Supervised Learning (DSL).** NeurIPS 2023. https://arxiv.org/abs/2306.04746 . File: egami2023_dsl_surrogates.pdf
- Using LLM labels directly gives biased estimates and invalid confidence intervals even at 80-90% accuracy. Fix
  this by hand-labelling a random subset *sampled with known probability* and combining the two sets in a
  doubly-robust way.
- For us: **add.** Draw the 50-row audit and the about-20 held-out spot checks by a RANDOM, recorded, stratified
  (by episode and LLM sign) sample, not by convenience. Then (a) estimate the label error rate per class, and
  (b) report held-out scores on the human-labelled subset, and a DSL-corrected score, next to the LLM-label score.

**[20] Aiyappa, R., An, J., Kwak, H. & Ahn, Y.-Y. (2023). Can we trust the evaluation on ChatGPT?** TrustNLP
(ACL workshop) 2023. https://arxiv.org/abs/2303.12767 . File: aiyappa2023_chatgpt_stance_eval.pdf
- ChatGPT's stance scores on SemEval-2016 rose by 8.6 macro-F points across closed updates, consistent with
  contamination of a public benchmark.
- For us: **challenge (leakage).** Affleck's interviews are public and likely in the pretraining data. An LLM that
  tags *question* text may use what it remembers of the *answer* (for example, "controversy" tags on questions it
  knows he pushed back on). Mitigate by replacing the subject's and host's names with placeholders before
  tagging, using a closed tag vocabulary, and testing tag-only predictiveness on a person the LLM cannot know.

## What the literature changes in our plan

Ranked by expected effect on the validity of the final claim:

1. **Power before held-out ([16], [13]).** Simulate the minimum detectable Brier-skill difference for 10 episodes
   with about 5% negatives, and put it in the pre-registration. If the power is under 50%, declare held-out a
   descriptive check, and make the CV episode-cluster estimate the headline.
2. **Leakage through LLM tags ([20], [7]).** Mask the subject's and host's names in question text before the LLM
   tags it, use closed vocabularies, and run a placebo: tags must not predict better than the question embedding
   alone on scrambled-name questions.
3. **Replace the decayed base rate with a dynamic latent model ([8], [9], [10]).** Use a hierarchical logistic
   model for P(neg): a random-walk intercept over years (Martin-Quinn), question-feature slopes (Gerrish-Blei
   cold items), an episode random effect and a format effect (Wordshoal). The decayed base rate stays as the
   baseline it must beat. The L2 multinomial stays as the simple fallback.
4. **Random, recorded audit sampling plus DSL ([19], [18]).** Draw the audit by stratified random sampling with
   known probabilities, and report held-out scores on human labels and DSL-corrected scores next to the LLM-label
   score. Inter-LLM agreement is not evidence of accuracy.
5. **Out-of-fold cluster bootstrap and the outer nested score only ([14], [15]).** Bootstrap per-record
   out-of-fold losses by episode. Never quote an inner-CV winner's score.
6. **Abstention as a curve ([17]).** Report risk-coverage and AURC, and pre-register a coverage target rather than
   a probability tau.
7. **Target-aware labels and shrinkage ([2], [3], [12]).** Label stance toward the question's target. Shrink over
   BGE target clusters nested under hand topics. Report held-out results split into seen and unseen target
   clusters.
8. **Ceiling and contrast rows ([5], [6], [4]).** Estimate a self-consistency ceiling from near-duplicate
   questions. Keep LLM twins as reference rows scored on calibration as well as accuracy. Keep kNN retrieval of the
   most similar earlier questions as the main feature, since [4] finds it the strongest individual signal.
