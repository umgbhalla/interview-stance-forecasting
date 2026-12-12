# Gold100 blind panel results

**Opus c fails TEST precision on both gated signs. Astra f fails DEV precision under both possible tie decisions. No engine qualifies for scale.** All passages are TRAIN. TEST here is the fixed second half of Gold100. No temporal evaluation inputs were opened.

Five independent agents, three Sonnet and two Opus, judged disputed targets and spans blind to coder identity and the prior decision. The panel reviewed 24 DEV and 27 TEST disputes from the original proxy comparison. Eight additional Astra DEV claims needed review. The other two extras were already represented by the Goldberg and fictional-character judgments. The panel accepted one of the eight. Apply the same supplemented DEV reference to both engines. No Astra TEST run was eligible.

Keep the 21 DEV and 15 TEST agreements. On disputed items, use the majority decision for presence and sign. One DEV judgment on prejudice split evenly between negative and neutral among four keep votes. Report both until an owner override arrives. Count one judgment for two accepted quotes about the same film outcome in DEV and the same monologue in TEST, joining the evidence spans. Keep one-to-one matching by target, dimension and overlapping evidence. Preserve the original [raw evaluation](label-engine-results.md) separately.

These references incorporate coder proposals. They can miss stances omitted by everyone and favor the participating coders. Two panel members share the Opus family with the original proxy. The Sonnet-only analysis below checks sensitivity to their votes. Neither reference is human gold.

## Decision

Required negative precision is 90%, positive precision is 85% and recall is 70% for both. Neutral is diagnostic. The [TEST matrices](../reports/panel-test.json) and [supplemented DEV matrices](../reports/panel-dev.json) include every sign, extra, miss and scope.

| Split and engine | Vote | Negative precision | In-turn recall | Full recall | Positive precision | In-turn recall | Full recall |
|---|---|---:|---:|---:|---:|---:|---:|
| TEST c | Five | 9/12 | 9/9 | 9/14 | 8/14 | 8/8 | 8/13 |
| TEST c | Sonnet | 9/12 | 9/9 | 9/14 | 9/14 | 9/9 | 9/14 |
| DEV c | Tie negative | 15/18 | 15/16 | 15/17 | 12/17 | 12/14 | 12/16 |
| DEV c | Tie neutral | 15/18 | 15/15 | 15/16 | 12/17 | 12/14 | 12/16 |
| DEV c | Sonnet | 15/18 | 15/16 | 15/17 | 13/17 | 13/14 | 13/16 |
| DEV f | Tie negative | 15/20 | 15/16 | 15/17 | 12/21 | 12/14 | 12/16 |
| DEV f | Tie neutral | 14/20 | 14/15 | 14/16 | 12/21 | 12/14 | 12/16 |
| DEV f | Sonnet | 15/20 | 15/16 | 15/17 | 12/21 | 12/14 | 12/16 |

TEST c recovered all 18 in-turn signs but produced 12 extras. Ten reference spans lie outside the supplied answer. Full recall counts those as misses. The Sonnet-only vote adds one positive, leaving both precision gates below threshold.

| TEST c, five votes | Predicted negative | Neutral | Positive | Miss in turn | Miss full |
|---|---:|---:|---:|---:|---:|
| Negative | 9 | 0 | 0 | 0 | 5 |
| Neutral | 0 | 1 | 0 | 0 | 0 |
| Positive | 0 | 0 | 8 | 0 | 5 |
| Extra | 3 | 3 | 6 | 0 | 0 |

## Presence

Cohen's kappa uses one yes/no judgment per passage. A single stance is sufficient. Each split has 50 passages. Presence agreement cannot measure agreement on individual claims. These are distinct from the planned cross-engine sign alpha.

| Engine and reference | In-turn kappa | Full kappa |
|---|---:|---:|
| c DEV original | .757 | .757 |
| c DEV initial Opus adjudication | .960 | .960 |
| c DEV five votes | .798 | .798 |
| f DEV five votes | .717 | .717 |
| c TEST original | .527 | .603 |
| c TEST five votes | .606 | .604 |
| c TEST Sonnet only | .645 | .643 |

The [initial presence report](../reports/turn-presence.json) and panel reports preserve the counts. Run `python -m decode_predict.panel_score export` with the private candidate and panel receipts to reconstruct the private references. The frozen score commands use `test` and `dev-extra` on the same module. They make no provider calls. Keep the TEST evaluation fixed.
