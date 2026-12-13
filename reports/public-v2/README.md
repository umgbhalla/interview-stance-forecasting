# Public release v2

[Download the 18 files at the immutable dataset revision](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/tree/ce084d2a9f6db7a9bd9f9552dddf447bf9feee34). The release uses CC BY 4.0. The [dataset card](../../docs/model-card.md) describes the tables, joins and evaluation limitations. The six original files remain available at [v1](https://huggingface.co/datasets/umgbhalla/ben-affleck-interview-stances/tree/e58f0de1997178bc6d7633d60bc08d9a44222e3a).

## Verify a download

In the downloaded folder, compare the SHA256 of `SHA256SUMS` to `e131e016204b3fb576e81fcb8dc932d4c8aed010647ab0a99274a4424ad92a08`, then run `shasum -a 256 -c SHA256SUMS`. The same [manifest](SHA256SUMS) is pinned here.

## Data preparation

The authorized projection used frozen artifacts only. With the private inputs restored at their original paths, `python -m decode_predict.public_v2` emits the six label and host-code tables under `runs/public-v2-labels/`. It verifies the TRAIN and evaluation parquet hashes, host-topic hashes and framing digests. It does not invoke a coder, fit a model or calculate a score.

The TRAIN label CSV, P3 state and P3 receipt retain the exact v1 bytes. The [code references](code-refs.json) distinguish the Hugging Face dataset ID from the GitHub source repository. The other six inputs are two occasion tables, coverage and registry tables, P11 state and aggregate metrics. All are pinned in the manifest. The longest field across all 11 CSVs is 33 characters. Only cryptographic SHA256 digests exceed 40 characters in the JSON metadata. No transcript, evidence, claim, free-text target or individual prediction is included.
