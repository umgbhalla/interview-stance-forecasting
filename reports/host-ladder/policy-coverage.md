# Ben Affleck · B2 policy coverage on reviewed TRAIN questions

This diagnostic uses the reviewed #4901 topic codes and policy flags with the original #4709 screen and #4756 episode windows. The [frozen results](README.md) retain their original tags. No held-out episode or new label was scored.

| Scope | Eligible questions | Share | Platform forecasts |
|---|---:|---:|---:|
| All TRAIN | 8/119 | 6.7% | — |
| Screened publisher | 7/96 | 7.3% | — |
| Screened inclusive | 7/105 | 6.7% | — |
| Publisher outer validation | 5/45 | 11.1% | 0/45 |
| Inclusive outer validation | 5/54 | 9.3% | 0/54 |

One policy question falls outside the screen. Two more lie in the initial training window. The same five eligible validation questions appear in both tracks. The three publisher folds have 1/16, 4/14 and 0/15 eligible questions. Inclusive folds have 1/17, 4/18 and 0/19.

B2 requires an affirmative review flag and matching P parent and leaf codes. A parent repeated as the leaf is valid. E, S, A and all other layers abstain. The reviewed file supplies topic and target type, but no directed policy proposition. One validation item concerns an event (P16.1619). Four concern the Congo (P19 and its subtopics). The [2012 platform](https://www.presidency.ucsb.edu/documents/2012-democratic-party-platform) supports regional peacekeeping. That does not determine a stance toward each Congo question. No eligible question identifies a matching action in the [dated codebook](../../docs/host-ladder.md).

An independently verified host-side `policy_proposition` can supply an exact target for a future comparison. Never substitute answer text, a coder's notes or a subject's party membership for that proposition. With no supported calls, B2 loss remains undefined.

Run `uv run --offline --locked --all-extras python scripts/host-policy-coverage.py` with the two pinned host input files under the subject's raw directory. The script reads the screened membership through the TRAIN loader, discards the old topic and target, and joins the reviewed fields by question, episode, date and attribution method.
