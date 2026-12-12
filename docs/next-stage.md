# Next-stage TRAIN selection, C7/C9/C11

Board #4838 registers the procedure after the #4752 diagnostic and before
this lane accessed any next-stage labels. Label creation time is unverified.
The #4756 procedure and #4787 power rule remain frozen. Do not rerank the
old cohort or promote B3 from that diagnostic.

Use `decode_predict.next_stage.next_cv(rows, tours)` on one screened TRAIN
track at a time, publisher first and inclusive as sensitivity. Use the typed question inputs from #4916 below.
Keep the BGE encoder and typed masking procedure fixed. Freeze the new inputs,
prompts, code and model hashes before fitting. This entry point returns
outer predictions and paired comparisons. Use the existing risk report
on those predictions for AURC and matched 80% coverage.

Each outer fit uses three expanding inner windows. In ascending complexity
order consider DriftTwin, B3 with k of 10, 5 and 3, then L2 logistic with
C of 0.01, 0.1 and 1. Select the first within one episode-bootstrap standard
error of the smallest inner binary log loss. Reuse the registered inner
negative threshold and confidence calibration. Only report outer results.

B3 ranks distinct questions from strictly earlier fit episodes by descending
cosine and ascending question ID. Split each vote among the question's
sign labels. Add 0.5 per sign and normalize by the number of retrieved
questions plus 1.5. With zero neighbors the distribution is uniform.

The TRAIN-only map in `configs/tours/ben-affleck.csv` uses the campaign
groups from research/qa_pairing_spec.md and #4530 manifest dates. The
single membership rule assigns p93 to the 2012 Argo tour because it also
appears in the cross-year Congo advocacy examples. Group the other three
advocacy appearances together. Treat January 2017 as Live by Night and
the two November 2017 appearances as Justice League. Use singletons for
unassigned appearances. These are assumptions about dependence.

Resample the same fixed validation losses 1,000 times with seed 0, first
by episode, then by tour. Keep the entire cluster together even across
validation windows. Report paired percentile intervals against drift.
Tour IDs affect uncertainty only. Skip the tour interval if there is only
one validation tour. Reject missing assignments.

## Question inputs amendment #4916

Use `decode_predict.typed_train.load_questions(raw, tables)` with the
subject's raw and derived directories. This checks SHA-256 pins for
the #4530 split, the original eligibility export, #4901 typed inputs and
#4914 features. It reads no labels. Of 119 TRAIN question IDs, 105 remain
after the initial scope screen. Exclude X02 and unresolved N02 for 103
questions including 95 publisher questions. The original #4756 screen
and model artifacts stay separate.

Use 384-dimensional BGE vectors computed from typed masked questions.
The categorical inputs are reference target type, parent and leaf topic,
and manifest-derived format. Group topic history by leaf. The numeric
indicator is the policy flag. Retain masked word count and the existing
prior-only features. No relationship, framing or controversy tags enter
this procedure. The fields are reference annotations and do not establish
the accuracy of any future tagger.

Before fitting, freeze the new label source separately. Restrict its source
IDs to the original membership list and join the screened questions by
question ID, episode ID, date and attribution. Recompute per-question
weights across linked labels. Do not score held-out questions under
this registration.
