# Government source sensitivity · Ben Affleck TRAIN

The speaker audit (#5261) found zero attribution errors. Keep these turns
in the primary run. For sensitivity, remove all five gov-* appearances
before training and validation, including gov-csis. This removes 137
stances from the 654 after host screening. The remaining 517 stances
cover 296 questions and 36 appearances. All four cutoffs stay fixed.

The comparison below separates changes in evaluation population from
changes in fit. The first column scores all 327 validation stances.
The next two columns use the same 216 non-government stances across
112 questions and 22 appearances. Source ID, path and fold matched
exactly for all 1,944 forecasts. Lower log loss is better.

| Path | All | Original fit on common evaluation rows | Refit without gov |
|---|---:|---:|---:|
| Uniform | .59845 | .59845 | .59845 |
| Prior | .59626 | .59626 | .59690 |
| Persistence | .58751 | .58462 | .58495 |
| P1 kNN | .58749 | .57868 | .57708 |
| P2 logistic | .59707 | .59638 | .59664 |
| P3 hierarchical | .58986 | .57976 | .58140 |
| P4 walk | .58804 | .58191 | .58519 |
| P6 stack | .59138 | .58278 | .57985 |
| Nested selection | .59845 | .59845 | .59845 |

P5 remains unavailable. The nested rule chose uniform in every refit
window. Its pooled 95% episode interval is .5434 to .6609. None of the
paired differences against persistence excludes zero. No terminal data
were used. See scores.csv for each window and paired.csv for intervals.

## Replay

At 28a3f11 follow scripts/run-v1.py through the load step and replace
the final call with the following code. Use a fresh output directory.

```python
excluded = rows.episode_id.str.startswith("gov-")
assert excluded.equals(rows.turn_id.str.startswith("gov-"))
run(rows.loc[~excluded].copy(), args.out)
```

For the middle column, filter the original predictions.csv to scope
full and the same non-government episode IDs. Apply path_report.metrics
to each path separately with its original question weights.
