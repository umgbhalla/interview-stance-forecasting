# Ben Affleck · leaf versus parent host topics

On 150 validation questions, nested selection chose uniform in every
window at both resolutions. Its pooled log loss was **0.5972**. P3
had the lowest observed full-sample loss. Leaf minus parent for P3 was
+0.0009 (paired 95% episode interval −0.0049 to +0.0071). Parent P3
scored 0.5743 compared with 0.5937 for the training prior. The paired
difference was −0.0194 (−0.0494 to +0.0080). Persistence performed
worse with parents, so improvement over that single comparator does
not establish a gain over the other floors. No path was promoted.

## Who entered the comparison

We used the #5310 release c4de0193 from the host-only coding of all
347 questions. The original eligibility screen still applies. The
full sample loses 13 X questions and four additional excluded IDs.
The 94 questions shared with the original host references lose six X
questions and the same four additional IDs. N01 and N02 remain in both
cohorts as unknown. The full sample contains 647 linked stances across
330 questions including 20 unknowns. The overlap contains 166 stances
across 84 questions including two unknowns.

This replaces the screening convention for #5307. Seven X questions
leave that comparison and one previously screened N02 returns. Its
149 validation questions therefore differ from the current 150.
The [original baseline](../train-v1/README.md) remains a separate record.
All four fits use the same 2011, 2013, 2016 and 2019 cutoffs, nested
1-SE rule and grids. The overlap is refitted independently. Parent-only
uses the parent as the leaf, removing the additional leaf effects.
P2 already uses the parent. P5 has no verified peer links.
No terminal records enter the run.

## Pooled negative log loss

The full sample scores 328 validation stances across 27 appearances.
The overlap scores 72 across nine. Each question carries one unit of
weight. Changes are leaf minus parent with paired 95% intervals from
1,000 episode draws. Lower loss is better. Intervals are exploratory.

| Path | Full leaf | Full parent | Full change [95% CI] | Overlap leaf | Overlap parent | Overlap change [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.6018 |  0.6394 | -0.0376 [-0.0787, +0.0030] | 0.5529 |  0.5666 | -0.0137 [-0.0677, +0.0668] |
| P0.prior | 0.5937 |  0.5937 | +0.0000 [+0.0000, +0.0000] | 0.5733 |  0.5733 | +0.0000 [+0.0000, +0.0000] |
| P0.uniform | 0.5972 |  0.5972 | +0.0000 [+0.0000, +0.0000] | 0.5815 |  0.5815 | +0.0000 [+0.0000, +0.0000] |
| P1 | 0.6028 |  0.5896 | +0.0132 [-0.0069, +0.0374] | 0.5458 |  0.5596 | -0.0138 [-0.0472, +0.0283] |
| P2 | 0.5914 |  0.5914 | +0.0000 [+0.0000, +0.0000] | 0.5744 |  0.5744 | +0.0000 [+0.0000, +0.0000] |
| P3 | 0.5752 |  0.5743 | +0.0009 [-0.0049, +0.0071] | 0.5320 |  0.5311 | +0.0010 [-0.0040, +0.0043] |
| P4 | 0.5870 |  0.5845 | +0.0025 [-0.0097, +0.0156] | 0.5421 |  0.5320 | +0.0101 [-0.0064, +0.0191] |
| P6 | 0.5801 |  0.5768 | +0.0033 [-0.0045, +0.0140] | 0.5415 |  0.5739 | -0.0324 [-0.0637, +0.0033] |
| selected | 0.5972 |  0.5972 | +0.0000 [+0.0000, +0.0000] | 0.5781 |  0.5805 | -0.0024 [-0.0080, +0.0062] |

## Full · leaf

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.5182 | 0.6475 | 0.5200 | 0.7546 | 0.6018 | 0.5401–0.6585 | 0.2060 | 0.0681 |
| P0.prior | 0.5779 | 0.6202 | 0.5175 | 0.6631 | 0.5937 | 0.5461–0.6402 | 0.2018 | 0.0518 |
| P0.uniform | 0.5817 | 0.6213 | 0.5322 | 0.6556 | 0.5972 | 0.5564–0.6374 | 0.2033 | 0.0568 |
| P1 | 0.5372 | 0.6385 | 0.4639 | 0.8392 | 0.6028 | 0.5202–0.6955 | 0.2022 | 0.0657 |
| P2 | 0.5848 | 0.6197 | 0.4973 | 0.6649 | 0.5914 | 0.5385–0.6419 | 0.2008 | 0.0467 |
| P3 | 0.5631 | 0.6156 | 0.4610 | 0.6551 | 0.5752 | 0.5143–0.6348 | 0.1933 | 0.0588 |
| P4 | 0.5459 | 0.6383 | 0.4829 | 0.6744 | 0.5870 | 0.5273–0.6435 | 0.1983 | 0.0852 |
| P6 | 0.5595 | 0.6167 | 0.4710 | 0.6796 | 0.5801 | 0.5207–0.6371 | 0.1955 | 0.0377 |
| selected | 0.5817 | 0.6213 | 0.5322 | 0.6556 | 0.5972 | 0.5564–0.6374 | 0.2033 | 0.0568 |

## Full · parent

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.6287 | 0.6440 | 0.5166 | 0.8367 | 0.6394 | 0.5782–0.7050 | 0.2220 | 0.1167 |
| P0.prior | 0.5779 | 0.6202 | 0.5175 | 0.6631 | 0.5937 | 0.5461–0.6402 | 0.2018 | 0.0518 |
| P0.uniform | 0.5817 | 0.6213 | 0.5322 | 0.6556 | 0.5972 | 0.5564–0.6374 | 0.2033 | 0.0568 |
| P1 | 0.5712 | 0.6206 | 0.4438 | 0.7585 | 0.5896 | 0.5091–0.6706 | 0.1982 | 0.0689 |
| P2 | 0.5848 | 0.6197 | 0.4973 | 0.6649 | 0.5914 | 0.5385–0.6419 | 0.2008 | 0.0467 |
| P3 | 0.5746 | 0.6118 | 0.4560 | 0.6447 | 0.5743 | 0.5112–0.6340 | 0.1932 | 0.0629 |
| P4 | 0.5702 | 0.6329 | 0.4700 | 0.6447 | 0.5845 | 0.5221–0.6443 | 0.1972 | 0.0890 |
| P6 | 0.5721 | 0.6113 | 0.4625 | 0.6596 | 0.5768 | 0.5149–0.6361 | 0.1942 | 0.0395 |
| selected | 0.5817 | 0.6213 | 0.5322 | 0.6556 | 0.5972 | 0.5564–0.6374 | 0.2033 | 0.0568 |

## Overlap · leaf

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.4922 | 0.7803 | 0.4452 | 0.6804 | 0.5529 | 0.4550–0.7182 | 0.1843 | 0.0494 |
| P0.prior | 0.5188 | 0.8635 | 0.4304 | 0.6565 | 0.5733 | 0.4652–0.7807 | 0.1920 | 0.0053 |
| P0.uniform | 0.5521 | 0.7570 | 0.4895 | 0.6365 | 0.5815 | 0.5137–0.7080 | 0.1958 | 0.0794 |
| P1 | 0.5572 | 0.6568 | 0.3664 | 0.8952 | 0.5458 | 0.4331–0.7224 | 0.1797 | 0.0427 |
| P2 | 0.5181 | 0.8680 | 0.4323 | 0.6545 | 0.5744 | 0.4653–0.7856 | 0.1924 | 0.0076 |
| P3 | 0.5004 | 0.7067 | 0.4261 | 0.6499 | 0.5320 | 0.4531–0.6674 | 0.1748 | 0.0586 |
| P4 | 0.5158 | 0.6867 | 0.4507 | 0.6540 | 0.5421 | 0.4704–0.6596 | 0.1779 | 0.1201 |
| P6 | 0.5077 | 0.6952 | 0.4365 | 0.7140 | 0.5415 | 0.4648–0.6741 | 0.1779 | 0.0985 |
| selected | 0.5188 | 0.8635 | 0.4452 | 0.6565 | 0.5781 | 0.4722–0.7807 | 0.1944 | 0.0298 |

## Overlap · parent

| Path | W1 | W2 | W3 | W4 | Pooled | 95% interval | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0.persistence | 0.5744 | 0.6928 | 0.4571 | 0.6398 | 0.5666 | 0.4820–0.6826 | 0.1917 | 0.1342 |
| P0.prior | 0.5188 | 0.8635 | 0.4304 | 0.6565 | 0.5733 | 0.4652–0.7807 | 0.1920 | 0.0053 |
| P0.uniform | 0.5521 | 0.7570 | 0.4895 | 0.6365 | 0.5815 | 0.5137–0.7080 | 0.1958 | 0.0794 |
| P1 | 0.5421 | 0.7188 | 0.4104 | 0.8105 | 0.5596 | 0.4600–0.7270 | 0.1822 | 0.1066 |
| P2 | 0.5181 | 0.8680 | 0.4323 | 0.6545 | 0.5744 | 0.4653–0.7856 | 0.1924 | 0.0076 |
| P3 | 0.4985 | 0.7125 | 0.4221 | 0.6486 | 0.5311 | 0.4498–0.6680 | 0.1743 | 0.0707 |
| P4 | 0.5030 | 0.6998 | 0.4282 | 0.6471 | 0.5320 | 0.4549–0.6600 | 0.1736 | 0.0570 |
| P6 | 0.5744 | 0.7044 | 0.4571 | 0.6952 | 0.5739 | 0.4878–0.6939 | 0.1950 | 0.1300 |
| selected | 0.5188 | 0.8635 | 0.4571 | 0.6398 | 0.5805 | 0.4748–0.7799 | 0.1960 | 0.0658 |

## Reproduce

Use the same private TRAIN paths as the baseline and the published
host-topic final.json. Use a new directory. The output includes local
predictions, curves, per-fold scores and checksums. The CSV scope
`reference` inside each run means all rows with a known topic in that
cohort. The `overlap` file prefix identifies the separate 94-ID analysis.

```sh
HF_HUB_OFFLINE=1 uv run --offline --locked python scripts/topic-resolution.py \
  --scale "$SCALE" --occasion "$OCCASION" --final "$FINAL" --out runs/resolution
```
