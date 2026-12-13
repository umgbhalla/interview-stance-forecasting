# Interview text redaction

The public repository uses brief paraphrases and training IDs because the source interviews are excluded from redistribution. The original codebook examples are kept privately for audit. The release removes verbatim interview examples from every historical version of the topic bank, its manual and the pairing specification. References to public surveys and research papers remain.

## Topic bank provenance

| Version | SHA256 of `research/topic_bank.csv` |
|---|---|
| Original private registration | `b73dece7a8be92c50c26fc5272b4bdaa327cc2bee053e414cafbe606c6f3b3f7` |
| Public redaction | `51ac3eca5b123c83a1ccad17f05f6e50e0d935b204b0c00c3f674540dfd8dad8` |

All 83 topic IDs, parent links, labels, definitions, exclusions and source references are identical. Changes are confined to the example column and illustrative wording in inclusion rules. The historical labels and model states were not regenerated. Live coding now uses the redacted prompt examples, so a new language model call need not reproduce a historical annotation.

## Reading historical receipts

Historical receipts keep the original byte hashes and commit IDs. Use the following mapping to locate their public counterparts. Commit dates describe the original work. The public mirror was prepared on 2026-12-13.

| Artifact | Original commit | Public commit |
|---|---|---|
| P3 source | `b8c9900d76cd8816e94499fc1e2004388f11bc7b` | [`af3cbae8eb06ff5de3c467220371ec37557868f3`](https://github.com/umgbhalla/interview-stance-forecasting/tree/af3cbae8eb06ff5de3c467220371ec37557868f3) |
| Registration | `e989bb5b237006a8ac217f7728a99dcc318b2729` | [`91ac73b9ad015941a5ad9d8f54f9f68819d1114e`](https://github.com/umgbhalla/interview-stance-forecasting/tree/91ac73b9ad015941a5ad9d8f54f9f68819d1114e) |

The active topic readers and public release references pin the public bank. The frozen registration preflight and P7 history checks still require the original private inputs for exact replay. The public ASK path can use the released numeric state and public bank directly.
