# Synthetic stance prediction · M6

**Pipeline test only.** 40 invented questions cannot establish model quality.
Reproduce from the repository root with `uv run --locked dp fixtures --seed 0`
and `uv run --locked dp report`. The first run needs the pinned public BGE assets.

![Accuracy and macro-F1 with 95% intervals](twins.png)

## How the inputs become predictions

1. **Ingest.** The fixture replaces dated public interviews with 12 invented answers.
   A real run keeps attributed turns local and records source dates in the manifest.
2. **Freeze.** All fixture answers precede the questions. Real runs freeze the oldest
   80% of episodes for training and publish the split hash before extraction.
3. **Transform.** Synthetic T1 provides topic, stance (−2 to +2), hedge and evidence.
   T2 summarizes topic history. T3 contains two axis placements. T4 holds canonical
   questions. Real extraction masks names and validates exact quote spans.
   Real evaluation waits for Umang's approval of at least 45 of 50 checked records.
4. **Build questions and fit.** Coverage means a topic occurs in training. The demo
   retains the four original questions and appends nine monthly rounds with
   uniformly sampled stances (NumPy seed 0) to exercise the graphs. It
   uses “What about [topic]?” and fixed mock probe guesses (books +2, music 0,
   games +1, gardening −1). A match with gold marks a leak for this diagnostic only.
   No gold or probe flags enter the twins. Last stance abstains on new topics.
   Majority uses the training mode. A depth-3 tree and seeded forest learn from
   prior-only T2 features. Content recomputes BGE-small-en-v1.5 CLS vectors and
   searches all training answers by exact cosine. Ties use the first row.
   On 11 strictly earlier-date training links, the cutoff **0.8145514**
   maximized macro-F1, then accuracy, then cutoff (cosines rounded to seven decimals).
   Lower scores abstain. Inspect [links](links.csv) and [outputs](predictions.csv).
5. **Hybrid comparison.** M5 quote and axis features, dynamic inference and LLM
   comparisons are outside this fixture run. No real subject or probe was scored.
6. **Score.** Abstentions count as misses and as false negatives for the true class.
   Macro-F1 averages over stances present in gold or predictions in each sample.
   Both metrics use 1,000 paired question resamples within each group (seed 0),
   with percentile bounds at 2.5% and 97.5%. Empty groups have no estimate.
   Singleton intervals collapse. Questions from one episode may be correlated.

## Coverage and topic breakdown

![Accuracy by coverage](coverage.png)

![Per-topic accuracy and macro-F1](topics.png)

## Calibration

Before abstention, group nearest links by cosine in tenths (negative values in
the first bin, 1 in the last). Confidence is (training hits + 1) / (training
links + 2) in that bin. Empty bins give 0.5. Dots group identical estimates.
The diagonal represents perfect calibration.

![Content reliability](calibration.png)

[Full scorecard including leaked and clean groups](scorecard.md) · [JSON](scorecard.json)
