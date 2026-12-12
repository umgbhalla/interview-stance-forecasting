# Ben Affleck · C7, C9 and C11 convergence replay

**No empirical ranking.** The provisional DEV join has nine distinct dates in total.
The largest eligible stratum covers four. The registered minimum is eight per
stratum. The DEV scoreboard contains counts only. Blank metrics mean unavailable.

| Attribution | Medium | Signs | Questions | Dates |
|---|---|---:|---:|---:|
| Publisher | Talk | 17 | 8 | 4 |
| Publisher | Political news | 6 | 4 | 2 |
| Publisher | Print Q&A | 3 | 2 | 2 |
| Caption excerpt, unverified | Junket | 2 | 1 | 1 |

Provisional coder C supplied 38 own, on-target signs on 24 questions from
50 DEV turns. The original v3 features cover four of those questions.
The separate DEV host projection (#5127) covers 31 of 50 turns and retains
28 signs on 15 questions after the five-key join. The ten remaining signs
lack eligible host features. Each host record must match freeze-01 TRAIN
by episode and date. Only IDs, dates and attribution come from dev-host.csv.
The independent double-code and alpha are pending. No R6, TEST or held-out
examples enter either run. A new freeze and registration are required before
fitting confirmed outcomes. Historical registration #4756 stays unchanged.

## Reproduce offline

Use the repository root and an empty output directory for each run.
The DEV command takes the folder with the two pinned DEV CSVs (#5125),
the DEV-only host feature parquet (#5127) and the derived folder with
appearance_context.parquet and ingest-v2/freeze-01/registry.json.
Input, code, config and result digests are in each manifest.

```sh
uv run --offline --locked python scripts/paths.py dev --labels "$DEV_DIR" \
  --features "$DEV_FEATURES" --context "$CONTEXT_DIR"
uv run --offline --locked python scripts/paths.py synthetic
```

The synthetic run needs the P3/P4 implementation from lane/dp-paths-dyn
16326dee. While it is queued, reproduce the integration in an ignored
directory in your own cowtree.

```sh
mkdir -p runs/paths/integration/src
cp -R src/decode_predict runs/paths/integration/src/
git archive 16326dee src/decode_predict/dynamic_paths.py src/decode_predict/negativity.py | tar -x -C runs/paths/integration
PYTHONPATH="$PWD/runs/paths/integration/src" .venv/bin/python scripts/paths.py synthetic --out runs/paths/integration/result
```

## Synthetic verification

The fixture has 20 episodes and 60 questions with 80 linked answers.
Each of nine forecasting policies covers the same 60 outer answers on
45 questions in three expanding windows. The P5 row records zero verified
peer items against a minimum of 30. No substitute enters selection.

- Each question has unit mass divided among its answers. Only earlier dates
  enter a fit. Each outer prefix has at least five dates and three inner
  validation windows. The one-standard-error rule prefers simpler paths in
  floor, kNN, logistic, hierarchical, walk, stack order.
- P0 uses uniform, training rate or latest topic date. P1 ranks earlier
  questions by 80% cosine and 20% topic leaf match. Each question contributes
  its negative fraction once. Both count models add half a vote per sign.
  P2 uses L2 and named categorical interactions through order four with year
  scaled on the fit prefix. A single-class fit falls back to the prior.
- P3 and P4 use the fixed settings in #5114. P6 weights strict winners over
  the best floor by exp(−inner log loss). An empty set uses the best floor.
  Its inner predictions use only preceding inner windows, starting with the
  training prior. The synthetic fixture exercises floor fallback. A separate
  test checks two simultaneous winners and a tie.
- Log loss, Brier and ten-bin ECE use 1,000 shared bootstrap draws by episode
  and separately by tour. Risk is binary error by decreasing distance from
  0.5, with question ID breaking ties. AURC averages every retained prefix.
  Cold-start counts distinct earlier questions on the leaf in the fit window.
- The ceiling share divides binary accuracy on later matched appearances by
  observed binary retest agreement on those same pairs. Only forward-oriented
  verified items within 60 days in one tour qualify. The synthetic example
  has 21 pairs across eight tours. No real canonical retests are available.
  This ratio describes accuracy only. It does not normalize log loss or Brier.
