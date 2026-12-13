# Token usage and cost

Of the 500 requests, 272 were completed by the models (usage below); the rest received the reference-rule plan and used no tokens. Cached replays carry the original call's tokens.

## Final full-dataset run (the run that produced output.csv): 500 requests

| Provider | Model | Calls | Cached replays | Input tokens | Output tokens | Total tokens | Est. cost (USD) |
|---|---|---|---|---|---|---|---|
| google_genai | gemini-3.5-flash-lite | 592 | 0 | 922,651 | 171,219 | 1,093,870 | 0.7048 |
| groq | openai/gpt-oss-120b | 37 | 0 | 67,441 | 30,913 | 98,354 | n/a |
| **Total** | | 629 | 0 | 990,092 | 202,132 | 1,192,224 | n/a |

| Per request | Value |
|---|---|
| Requests | 500 |
| Average model calls | 1.26 |
| Average tokens | 2,384 |
| Estimated cost per request (USD) | n/a |

## One-time creative preprocessing (88 media files, vision descriptions cached and reused)

| Provider | Model | Calls | Cached replays | Input tokens | Output tokens | Total tokens | Est. cost (USD) |
|---|---|---|---|---|---|---|---|
| google_genai | gemini-3.5-flash-lite | 88 | 4 | 416,569 | 49,020 | 465,589 | 0.2475 |
| **Total** | | 88 | 4 | 416,569 | 49,020 | 465,589 | 0.2475 |

| Per request | Value |
|---|---|
| Requests | 88 |
| Average model calls | 1.00 |
| Average tokens | 5,291 |
| Estimated cost per request (USD) | 0.00281 |

## Overall (all sections; per-request averages use the main run's request count)

| Provider | Model | Calls | Cached replays | Input tokens | Output tokens | Total tokens | Est. cost (USD) |
|---|---|---|---|---|---|---|---|
| google_genai | gemini-3.5-flash-lite | 680 | 4 | 1,339,220 | 220,239 | 1,559,459 | 0.9524 |
| groq | openai/gpt-oss-120b | 37 | 0 | 67,441 | 30,913 | 98,354 | n/a |
| **Total** | | 717 | 4 | 1,406,661 | 251,152 | 1,657,813 | n/a |

| Per request | Value |
|---|---|
| Requests | 500 |
| Average model calls | 1.43 |
| Average tokens | 3,316 |
| Estimated cost per request (USD) | n/a |

Billing: the runs used free-tier keys, so nothing was charged. Estimated cost applies the per-million-token list price given for a model; n/a means no price was applied.
