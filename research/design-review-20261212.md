DESIGN REVIEW (independent Opus reviewer, read-only, main 6028bb1). The @hyperion orchestrator accepts it. It now sets the plan.

FINDINGS
1. Topic + date carry almost no signal. Agreement on the same topic is 0.45 within an episode and 0.46 across episodes, against 0.43 chance. A topic-prior AUC for P(neg) is about 0.55. Today's +0.05 to +0.07 macro-F1 is close to the ceiling for these inputs.
2. Macro-F1 over 5 classes misleads: -2 is about 1% and 0 about 4%. RF "beats majority" on macro-F1 but LOSES accuracy (-0.087 [-0.167, -0.007], final4530/all).
3. Labels: the human audit has not started (audit.csv *_ok columns are blank). Haiku and Sonnet agree on the exact stance 74% of the time, on the SIGN 98%, and on the topic 81%. Only the sign is a reliable label.
4. Clustering: 351 records from 36 episodes, median 2 per episode. Episode p2 holds 85 records (24%). Fold 1 has 91 rows, 78 of them from 4 episodes, and fold 3 has 14. The record-level bootstrap is too narrow.
5. T2 train/predict mismatch: for 206 of 320 training rows, "last stance" comes from the SAME episode, but at predict time it always comes from earlier episodes. Recency is measured to the last training day, not to the question date.
6. Distribution shift: held-out is 10 episodes from 2025-26, 8 of them caption film promos. Train is 84% publisher, with 163 of 351 records from 2000-04 politics. The negative share falls from 28% (2000-04) to 13% (2015-19) to 5% (2020+).
7. Multiple comparisons: 14 twins x 2 tracks x at least 6 rerun dirs. Picking the best on CV means the winner's score is inflated.
8. hybrid-tree uses Sonnet's PREDICTED quote_stance. It breaks the owner's no-LLM-predictor rule.

PLAN
- Target: the stance SIGN {neg, 0, pos}. Primary probabilistic target: P(neg). The 5-class result is secondary.
- Prediction unit: the host's QUESTION before each answer, plus its topic. Ingest the host turns. T4 questions written by an LLM from the answer leak the answer.
- Features come only from the question and from EARLIER episodes:
  - LLM-extracted tags from the question text only: target type, relationship to the subject, framing, whether it is about a controversy, format.
  - BGE kNN negativity over earlier questions.
  - Shrunken negativity by topic and by target type.
  - A time-decayed base rate.
  - Nothing derived from the answer.
- Model: L2 multinomial logistic, or a hierarchical ordinal model. Calibrated, with a neg threshold chosen in CV and abstention when max-p < tau at 80% coverage.
- Selection: nested, EPISODE-grouped expanding CV with a small grid. Pick the simplest model within 1 cluster-SE of the best log-loss for P(neg). If nothing beats the decayed base rate, the base rate IS the primary.
- Before any held-out step, post a PRE-REGISTRATION with the code, prompts and model hash.
- Eval:
  - Primary: log-loss / Brier skill vs the decayed base rate.
  - Co-primary: sign macro-F1 and balanced accuracy, with abstention counted as an error.
  - Secondary: 5-class macro-F1, QWK, MAE.
  - Paired CLUSTER bootstrap over episodes, plus leave-one-episode-out.
  - LLM twins appear as reference rows only.
- Held-out: audit gate (45 of 50 and Umang approves), freeze, ingest, frozen Haiku labels, about 20 blind human spot-checks, question-only features, score ONCE.
