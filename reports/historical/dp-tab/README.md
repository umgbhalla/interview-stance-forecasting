# Tabular TRAIN archive, 12 December 2026

These historical reports used provisional labels. Use the [host evaluation
guide](../../../docs/host-eval.md) for the current evaluation protocol.
No held-out episode contributed to these results.

| Snapshot | Scope |
|---|---|
| [Registered power and risk curves](host-power/README.md) | C7 and C11 supplement #4787 to #4756 |
| [Host question ladder](host-c9/README.md) | C9 comparison #4821, before the separate B0 and B2 integration |
| [Publisher](extracted-history/publisher/tabular.md) and [inclusive](extracted-history/all/tabular.md) | Earlier five-class diagnostic using extracted history |
| [Publisher](retired-m5/publisher/tabular.md) and [inclusive](retired-m5/all/tabular.md) | Retired five-class M5 experiment with historical LLM guesses |

Both older snapshots use record resampling. They cannot establish an
episode-level gain. Their hybrid rows are reference only. No LLM guesses
enter the registered predictor.

The [primary pins](primary-pins.json) preserve the original manifest hash,
code, prompt and model hashes, and the frozen policies. Inner-fold scores
are omitted. The [power registration](host-power/registration.json) pins
the original generated artifacts. The archived Markdown changes the link
targets and displays DriftTwin as B6 under the later owner mapping.

The [CSV checksums](derived-sha256.txt) use paths relative to the private
dataset root. The historical CSVs are under
[the tabular run directory](https://huggingface.co/datasets/umgbhalla/decode-predict-stage1/tree/787b174fc4cba8243aa9d0b043fd2570c23a48a4/runs/2026-12-12-dp-tab).
Run `shasum -a 256 -c derived-sha256.txt` from a checkout of the dataset
with the checksum file available there. The report images are included here.

Verified all 63 CSVs against private dataset revision `787b174fc4cba8243aa9d0b043fd2570c23a48a4`.

[Retired R6 TRAIN diagnostics and checksums](r6/README.md) are archived separately because that label set failed recall review.
