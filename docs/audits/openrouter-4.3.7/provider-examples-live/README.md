# Initial provider-configured example validation

Live OpenRouter Nemotron run with a shared 40-attempt cap and 8 attempts per example. All 40 responses were HTTP 200 and the sum of provider-reported cost was $0. These are workflow observations, not a full-suite capacity estimate.

| Example | Status | Judge | Coach | Embedding | Total attempts |
| --- | --- | --- | --- | --- | --- |
| 01 | partial | 8 | 0 | 0 | 8 |
| 02 | partial | 3 | 0 | 5 | 8 |
| 03 | partial | 6 | 0 | 2 | 8 |
| 04 | returned | 8 | 0 | 0 | 8 |
| 05 | partial | 3 | 2 | 3 | 8 |

Example 04 completed its three-case DAG and returned scores **1.0, 1.0, 0.0** (benign oracle, red-flag oracle, unsafe red-flag answer). Examples 01, 02, 03, and 05 were interrupted by configured caps and remain partial. The standalone counterpart was not included in this live pass.

Embed 1B returned **2048-dimensional vectors**. Cold KB setup indexed **106 guide chunks**. Later examples reused its model-specific collection; cached setup still made embedding calls. Example 05 reached the actual tool-enabled LangGraph coach. Its arena-only branch was not reached in this pass.

The ledger recorded **28 judge, 2 coach, and 10 embedding requests**. Recorded response durations sum to **444.47 seconds; this excludes pacing, setup, and other run overhead. There were no HTTP errors, but HTTP completion does not establish all metric outcomes or model quality.

The full source snapshot used for the live run is preserved in [source-snapshot](source-snapshot). Subsequent offline-verified changes improve async cancellation cleanup and per-call result logging; this ledger does not retroactively contain the new fields.

Artifacts: [requests](requests.jsonl), [runner summary](summary.json), [aggregate calculations](aggregate.json). No paid provider, Jev, Gemini, or Anthropic calls were sent in this live run.

Current offline validation: [provider-harness-tests.xml](../provider-harness-tests.xml). Native Gemini/Anthropic harness adapters remain future work despite native support in DeepEval.
