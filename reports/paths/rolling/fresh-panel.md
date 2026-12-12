# Ben Affleck · fresh-50 TRAIN panel result

This completes the pre-panel comparison in fresh-presence.json. The panel
accepted 138 of 145 blinded union items. All 145 decisions mapped to the
original 50 passages. Presence means any stance in a passage. It includes
off-target claims. The model uses a narrower on-target subset.

| Compared with the panel | Both yes | Coder only | Panel only | Neither | Agreement | Cohen’s κ |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 40 | 1 | 1 | 8 | 48/50 | 0.8645 |
| Independent Opus | 40 | 1 | 1 | 8 | 48/50 | 0.8645 |
| Independent Sonnet | 40 | 0 | 1 | 9 | 49/50 | 0.9351 |

V1 and the panel agreed on 116 of 118 matched signs (98.3%). This passes
the 90% sign threshold. The 118 paired signs differ from the 118 unanimous
presence votes. Independent Opus matched 97 V1 claims and Sonnet matched
68. A high passage agreement can coexist with missed individual claims.
The union includes V1 proposals, so the panel is a shared review of proposed
items. It cannot measure joint omissions or establish human accuracy.

Run the following on the private frozen inputs with the scorer from 3032fcc.

```sh
python scripts/fresh-presence.py "$FRESH_DIR" --panel "$FRESH_DIR/adjudicate_panel.csv"
```

The aggregate output in fresh-panel.json agrees with the separate validation
lane on all three panel kappas. No held-out records enter these comparisons.
