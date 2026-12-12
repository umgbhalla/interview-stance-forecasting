# C4 and C11 probability audit

Use this design for training label diagnostics and out-of-fold loss
correction. Keep the historical topic sample in `audit.csv` separate. Its
review cells and gate remain untouched. No held-out material enters this
command.

```sh
uv run --locked python -m decode_predict.audit_design configs/ben-affleck.yaml
```

## Population and draw

The unit is one original T1 source_id linked to a host question. The plan in
`configs/audits/ben-affleck.yaml` pins the training split, the complete
host-record frame hash, the 128-bit public random seed and the exclusions.
Before drawing, we removed 22 records on 14 questions about personal
relationships, family, health or recovery. This was a contextual scope
review. A fictional father role, for example, is about casting. Source
permission review is separate.

The population has 173 records across 105 questions in 20 episodes. The
publisher subset has 162 records on 96 questions. Never extrapolate these
weights to the excluded records, to all 351 opinions or to a question-level
estimand. Keep repeats of a question together in an episode.

Stratify by episode and machine sign. Assign one draw to each of 36 nonempty
cells. Apportion the remaining 14 draws in proportion to remaining capacity,
using largest remainders and stable episode/sign order for ties. Within each
cell, sort by SHA-256 of the UTF-8 string `seed|source_id` and take the first
n_h records without replacement. The public seed was drawn before selection
and posted in 4708. Each eligible record has probability n_h / N_h. The
minimum is 5/39. The 50 inverse probabilities sum to 173. The sample includes
41 publisher and nine caption rows. Several cells have only one sampled
record. Do not claim a within-cell variance estimate for those cells.

## Separate files and roles

Under `data/derived/ben-affleck/`, use `audit-eligible-train-host-v1.csv`
as a membership list. Use `audit-design-train-host-v1.csv` only after
freezing predictions. It includes the machine sign, cell counts, rank,
selection flag, probability and inverse weight for every eligible record.
Do not pass these columns to feature extraction, fitting or prediction.

Review `data/raw/ben-affleck/audit-train-host-v1.csv` locally without opening
the design file. Verify speaker, quote and target separately. Use the host
question to identify the target. Record -1, 0 or 1 for negative, explicitly
balanced or positive stance toward that target. A different target, unclear
evidence or an incorrect speaker requires notes and adjudication. Never
encode missing evidence as zero. Preserve IDs. The command will not replace
reviewer edits. A new frame or sample requires a new version.

## Design-based correction

Following [Egami et al.](https://arxiv.org/abs/2306.04746), use the fixed
machine-label loss as the surrogate for human-label loss. For one model,
pass `corrected_mean` the complete design and two dictionaries keyed by
source_id. The first holds per-record machine-label losses for a prespecified
domain such as publisher outer-fold predictions. The second holds the
corresponding human-label losses for exactly the sampled records in that
domain. Freeze predictions before using human labels. Do not refit on them.

The estimate is the machine mean plus the sum of sampled human-minus-machine
loss differences divided by their inclusion probabilities and then divided
by the full domain size. Report the machine mean, descriptive unweighted
human-subset mean and corrected mean together. The helper is for additive
quantities such as Brier loss, log loss or class-specific error. It does not
directly correct macro-F1, skill ratios or AURC. A missing human loss blocks
the calculation. Preserve target mismatch counts separately. Review of
accepted extractions does not estimate recall. A separate annotated source
sample is needed to find missed opinions.

A later held-out spot check needs a separate frozen design and authorization.
If its budget is smaller than the number of episode/sign cells, this allocator
fails explicitly. Do not silently give eligible records zero probability.
