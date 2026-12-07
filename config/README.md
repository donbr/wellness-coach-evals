# Evaluation harness profiles

Keep model selection, operations, and scenario selection independent:

- `models/*.json`: role-specific adapters, model IDs, endpoints, key variable names, and generation options.
- `runtime/*.json`: timeout, output ceiling, pacing, total/per-example request caps, retry policy, execution mode.
- `scenarios/*.json`: original workflow paths and role dependencies.

The OpenRouter-free profile (`openrouter-free.json`) and Vertex AI profile
(`gemini-gcp.json`, using `GOOGLE_GENAI_USE_VERTEXAI=true`,
`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, and `gcloud` ADC) are both
runnable across `judge`, `coach`, and `embedding`. The OpenAI-compatible and
Gemini templates require explicit model selection. The `anthropic_native`
adapter remains future work.

> **`.env` overrides vs. profile JSON:** `AGENT_MODEL`, `EMBED_MODEL`, and
> `JUDGE_MODEL` in `.env` (supporting `provider:model` specs or bare OpenAI
> names) apply **only** when running `examples/01..05` directly.
> `scripts/provider_examples.py` ignores those `.env` overrides and injects
> model IDs and clients exclusively from `--models`.

Keys belong in the repository `.env` or exported environment, never profile JSON.
Templates are previews, not a claim that models or account pricing were checked.
The configuration loader rejects unknown fields, credential-bearing URLs, and
generation options that would override routing/runtime/schema controls.

Preview with independent profiles:

```bash
uv run python scripts/provider_examples.py --examples 01 04 \
  --models config/models/openrouter-free.json \
  --runtime config/runtime/examples.json

uv run python scripts/provider_examples.py --examples 04 \
  --models config/models/gemini-gcp.json \
  --runtime config/runtime/examples.json

uv run python scripts/openrouter_probe.py --role embedding --cap 2 \
  --models config/models/openrouter-free.json \
  --runtime config/runtime/probe.json --output reports/raw/configured-embedding.jsonl
```

`probe.json` preserves the original 45-second HTTP timeout and 8-attempt hard
maximum for the small probe. `examples.json` selects a 180-second HTTP timeout,
40 total attempts and 8 per example. Both use a 4096-token ceiling, 3.1-second
dispatch pacing, zero SDK retries and one DeepEval attempt. These values are
test controls, not guarantees of completion or latency predictions. HTTP timeout
settings are distinct from a total run deadline or a metric-task timeout.

The example harness supports `execution: "sync"` or `"async"`. The small probe
always executes its existing async path; its runtime execution field is included
for provenance, not an alternate implementation. The old probe's `--model` and
`--cap` overrides remain available. Its model selection is OpenRouter-only;
use `provider_examples.py` for a different profile/provider.

For a new native adapter:

1. Add the required optional SDK dependency and implement all used role interfaces.
2. Inject counted sync/async transports; do not bypass the shared budget, pacer or endpoint/model guards.
3. Close owned clients on normal completion, cancellation and budget stops.
4. Register it as implemented only after mocked contract/transport tests pass.
5. Select a versioned model, run an explicitly budgeted live sample, and retain per-role results.

See [provider examples](../examples/providers/README.md) for entrypoints, reports,
request accounting, Qdrant separation and implemented-versus-future coverage.
