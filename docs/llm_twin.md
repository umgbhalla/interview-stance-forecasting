# Sonnet stance twins

Use the same training prefix and targets for both variants. Run from the repo
root with ANTHROPIC_API_KEY in the runtime environment. Each cache miss sends
a masked prompt to claude-sonnet-5-5. The shared transform client hashes the
model, prompt and response schema into runs/llm_cache/responses/<sha256>.json.
Keep this ignored cache for replay. Changing the prompt or quote order makes
a new request.

```python
from decode_predict.llm_twin import LLMTwin, probe_flags

# fit_t1 and valid_t1 come from one expanding fold within frozen training IDs.
predictions = {}
for k in (5, 0):
    twin = LLMTwin(k=k)
    twin.fit(fit_t1)
    predictions[twin.name] = twin.predict(valid_t1[["topic", "date"]])

questions = valid_t1.rename(columns={"stance": "gold_stance"})
questions["leaked"] = probe_flags(questions, probe)  # probe.parquet
```

T1 has no split column by default. Select frozen training IDs before making
folds. The twin rejects non-train labels when supplied. It retains only
dates, topics and masked quotes. Within a topic, it ranks distinct quotes
from earlier days by token Jaccard similarity to the topic and optional
question, breaking ties by recency. Use only topic and date in CV because
T4 questions were derived from answers. Masking follows the configured name
list and may miss unlisted people.

The prior uses the same prompt with an empty quote list. Both variants can
abstain (None). With no eligible evidence they share a cached answer. The
existing Sonnet leak probe forces a guess per topic and cannot abstain.
Use its agreement with gold only for reporting. Neither agreement nor a
masked prior establishes that the model recognizes a specific person.

## Initial train-only check

Private dataset revision 6b98a3520e94ee20e5bd2be9b9d89f3306afc642,
split b5384c56569d5c80a5a5a7bd7a870078f981a1deb078a53b03b071f798e87e91.
Split sorted unique dates from all 41 training episodes with
`numpy.array_split(dates, 4)`. Use the first block for warmup and expand
after each validation block. Training and validation row counts were
88/16, 104/8 and 112/3. Count abstentions as incorrect.

| Model | Correct | Macro-F1 | Abstained | Probe match | Probe mismatch |
| --- | ---: | ---: | ---: | ---: | ---: |
| llm | 7/27 | 0.1835 | 14 | 4/6 | 3/21 |
| llm-prior | 7/27 | 0.1749 | 16 | 5/6 | 2/21 |

These small folds use provisional labels. No held-out answers were scored.

## Abstention audit and revised prompt

On replay of the original 27 targets, 13 of 14 quote abstentions were
explicit Sonnet abstentions on the catch-all topic other despite available
quotes. The remaining target lacked same-topic quotes. All 16 prior
abstentions were model choices, including the same 13 other rows. There
were no parse failures or fully masked inputs. These categories describe
observable evidence and responses, not the model's internal reasoning.

The revised prompt requests a forecast under uncertainty, uses the T1
intensity rubric and permits a prior estimate when evidence is weak.
Abstention is still valid. A zero requires mixed sentiment. Repeating the
original folds gave 20/27 correct with no quote abstentions and 9/27 with
13 prior abstentions. The quote twin predicted +1 on 26 rows, so accuracy
alone overstates the range of judgments it learned.

After predict, twin.diagnostics contains one row per input in order.
CV includes each model's prompt_hash, quote_count and abstention_reason.
Parse failure takes precedence, followed by fully masked content, no
eligible quotes for the quote variant, and explicit model abstention.
An empty quote list is intentional for the prior. A quote forecast with
no evidence reuses its prior. Usage receipts for new requests are in
runs/llm_cache/usage/<sha256>.json. Count unique hashes once across tracks.

Split #4530 used private dataset ab91ee16253523c977614d2509a56e9e771ab30f
and the matching subject configuration from 0fbb7e3. Use cv.folds on the
selected training episode dates and T1 rows for each track.

| Track | Model | Macro-F1 | Correct | Abstained |
| --- | --- | ---: | ---: | ---: |
| All | Quote | .1927 | 74/138 | 0 |
| All | Prior | .2288 | 74/138 | 25 |
| Publisher | Quote | .2179 | 93/156 | 0 |
| Publisher | Prior | .2210 | 81/156 | 28 |

All remaining abstentions were model choices. Eleven publisher quote
predictions had no eligible quotes and used the prior. Across both tracks
94 unique Sonnet responses used 50,823 input and 1,055 output tokens.
The prior led on macro-F1 in both tracks. The comparison cannot establish
that the model recognized the person.
