# Provider-configured example equivalents

These entrypoints reuse the original example workflows with explicitly supplied
judge, coach, and embedding clients. Model choices and operational settings live
in JSON files, not in copies of each example. The original OpenAI entrypoints
remain available at `examples/01_*.py` through `05_*.py` and `evals_async.py`.

## Configuration layers

| Layer | Default file | Responsibility |
| --- | --- | --- |
| Models and adapters | [openrouter-free.json](../../config/models/openrouter-free.json) | Role-specific model IDs, provider/adapter, API base URL, key environment-variable name, optional generation settings. No API key values. |
| Runtime | [examples.json](../../config/runtime/examples.json) | HTTP timeout, output-token limit, temperature, pacing, total/per-example request caps, retry policy, sync/async execution. |
| Scenarios | [examples.json](../../config/scenarios/examples.json) | Maps scenario IDs to original entrypoints and their role dependencies. Original functions/fixtures define the actual evaluations. |

The OpenRouter profile selects **Nemotron 3.5 Lightning `:free`** for judge/coach
and **Nemotron 3.5 Embed 1B `:free`** for embeddings. It requires OpenRouter
`:free` IDs and disallows fallback model arrays/plugins at the transport boundary.
Model-ID suffix checking is not a live catalog/pricing check.

Put `OPENROUTER_API_KEY` (for OpenRouter profiles) or `GOOGLE_GENAI_USE_VERTEXAI=true`,
`GOOGLE_CLOUD_PROJECT`, and `GOOGLE_CLOUD_LOCATION` (for Vertex AI profiles using
`gcloud` ADC) in the repository `.env` or export them. Existing exported values take
precedence. Preview mode does not load `.env` or construct clients. Model overrides
in `.env` (`AGENT_MODEL`, `EMBED_MODEL`, `JUDGE_MODEL`) apply only to direct
OpenAI `examples/01..05` runs and are ignored here.

## Preview and execute

From the repository root:

```bash
# Preview all five modular equivalents; no requests.
uv run python scripts/provider_examples.py --examples 01 02 03 04 05

# Run them with one shared 40-attempt cap and 8-attempt per-example caps.
# Omit --output to default to reports/raw/<profile>-<utc-timestamp> (gitignored).
uv run python scripts/provider_examples.py --examples 01 02 03 04 05 \
  --output reports/raw/nemo-examples-01 --live

# Preview one equivalent directly.
uv run python examples/providers/02_rag_and_trajectory.py

# Run the original example 01 deterministic-only path, with no inference.
uv run python examples/providers/01_baselines_and_gates.py \
  --output reports/raw/nemo-deterministic-01 --live -- --skip-llm

# Run only arena from original example 05, with its own explicit budget.
uv run python examples/providers/05_observed_and_arena.py \
  --cap 12 --per-example-cap 12 --output reports/raw/nemo-arena-01 --live -- --only arena

# The standalone nine-task equivalent can select the original tasks.
uv run python examples/providers/evals_async.py \
  --output reports/raw/nemo-standalone-01 --live -- --tasks 2 3
```

`--live` means execute the workflow; a deterministic-only workflow can finish
with zero requests. Arguments after `--` belong to the original example and
are allowed only with one selected scenario. The runtime profile defaults to
sync execution; the runner adds `--sync` to the original CLI in this mode.

All six counterparts are available:

| Entry point | Scenario | Work reused |
| --- | --- | --- |
| [01_baselines_and_gates.py](01_baselines_and_gates.py) | `01` | Deterministic gate, echo/oracle correctness and relevancy. |
| [02_rag_and_trajectory.py](02_rag_and_trajectory.py) | `02` | RAG contrasts and a real tool-enabled coach trajectory. |
| [03_multiturn_and_slices.py](03_multiturn_and_slices.py) | `03` | Frozen retention plus live coach slices, intervals and reports. |
| [04_jev_and_dag.py](04_jev_and_dag.py) | `04` | **DAG only by default.** Jev requires a separate typed decision profile/budget and is not replaced by a chat model. |
| [05_observed_and_arena.py](05_observed_and_arena.py) | `05` | Original observed workflow and pairwise arena. Outer tracing has the same granularity as the original. |
| [evals_async.py](evals_async.py) | `standalone` | The original nine-task runner; explicit `--tasks` can isolate stages. |

The workflows retain their original rubrics, including the currently documented
escalation scale mismatch. This makes provider comparisons inspectable without
silently changing what is being evaluated. Fixing or calibrating rubrics is a
separate change. ToolCorrectness receives an explicit judge configuration even
when its current tool-list comparison executes in code. Evaluation calls routed
through the runner's `evaluate()` binding disable cache reads/writes; other
original workflow cache controls remain visible in their CLI.

## Change models independently of runtime controls

```bash
cp config/models/openrouter-free.json /tmp/my-models.json
cp config/runtime/examples.json /tmp/my-runtime.json
# Edit /tmp/my-models.json and /tmp/my-runtime.json, then preview:
uv run python scripts/provider_examples.py --examples 02 \
  --models /tmp/my-models.json --runtime /tmp/my-runtime.json
```

Generation options such as OpenRouter reasoning controls belong in each role's
`generation` object, for example `{"extra_body": {"reasoning": {"enabled": false}}}`.
Whether a selected model accepts them is a measured endpoint question. Routing,
model, tools, schema/logprob flags, token ceiling and temperature are reserved
for the harness/runtime, not arbitrary generation overrides. Unknown profile or
runtime fields are rejected. Automatic SDK retries are fixed at zero and
DeepEval attempts at one; any explicit recovery experiment must be separately
implemented and counted rather than hidden in client settings.

`--cap` and `--per-example-cap` can override JSON budgets for a specific run.
Default pacing is 3.1 seconds between dispatch reservations across all roles
and threads in one process. Separate processes do not share a budget or pacer.
The 40/8 defaults are limits, **not estimates of full-example request counts**;
many full workflows will end partially under them.

## Outputs and partial results

Live execution creates `requests.jsonl` and `summary.json` in the output
directory (default: `reports/raw/<profile>-<utc-timestamp>`, gitignored under
`reports/`). Use `reports/raw/` for immutable run ledgers, `reports/interim/`
for per-example slice reports, and `reports/processed/` for cross-run
aggregates. It refuses to overwrite an existing request ledger. Original
reports are saved alongside these files for workflows that produce reports.
The plan records model/runtime/source/fixture hashes and versions are checked
against installed DeepEval 4.3.7. Requests record role, example, model, status,
duration, usage, finish reasons and sanitized limit-source metadata.

```bash
jq '.results, .dispatched' reports/raw/nemo-examples-01/summary.json
jq -c 'select(.event == "response")' reports/raw/nemo-examples-01/requests.jsonl
```

- `returned`: the original workflow returned; this is not a semantic quality pass.
- `partial`: an example hit its budget or a terminal request stop.
- `metric_errors` / `error`: inspect metric tables and transport events.
- `not_run`: the shared cap or a terminal provider failure prevented the example.

A per-example cap allows later examples to be attempted within the remaining
shared budget. HTTP auth/quota/rate-limit/server failures stop dispatch globally;
the runner does not automatically switch models or use paid fallback. Budget
stops bypass broad metric exception handlers. Async task-group stops are
recorded as partial results, not completed examples. Inspect artifacts even if
the process returns exit status zero.

Qdrant storage defaults to `.deepeval/provider-qdrant/<embedding-profile-hash>`
with a corresponding collection name. This separates provider/model/generation
configurations from existing OpenAI collections. Cached setup and retrieval can
still make embedding requests; those are counted. Use `--storage-root` to choose
a fresh location for a cold-indexing experiment.

## Other providers: implemented versus future

| Profile | Harness state |
| --- | --- |
| OpenRouter free | OpenAI-compatible judge, coach/tool and text embedding clients implemented; model behavior still requires live measurement. |
| [OpenAI template](../../config/models/openai.template.json) | Same counted OpenAI-compatible transport; fill explicit role model IDs before live use. No live OpenAI comparator is established by this work. |
| [Anthropic template](../../config/models/anthropic.template.json) | Reserved native adapter/profile shape; harness transport and optional SDK integration are **future work**. |
| [Gemini Vertex AI](../../config/models/gemini-gcp.json) | `gemini_native` counted transport (`google-genai` + `langchain-google-genai` + DeepEval `GeminiModel`) implemented across `judge` (`gemini-4-neon`), `coach` (`gemini-4-hydrogen`), and `embedding` (`gemini-embedding-2`). |
| [Gemini template](../../config/models/gemini.template.json) | Uses the implemented `gemini_native` adapter; fill explicit model IDs before live use. |

DeepEval already supports native Anthropic and Gemini models. In this harness,
`openai_compatible` and `gemini_native` both have counted transports across
`judge`, `coach`, and `embedding`; `anthropic_native` remains future work.
Templates deliberately contain no guessed current model IDs, and unsupported
adapters stop before credentials or dispatch. A provider exposing an
OpenAI-compatible endpoint can use that implemented adapter with an explicit
configuration, but native SDK behavior is a separate test.

Offline checks:

```bash
DEEPEVAL_DISABLE_DOTENV=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run pytest tests/test_provider_harness.py tests/test_openrouter_compatibility.py -q
```

Those checks exercise transport caps across roles/examples, terminal stops,
native judge sync/async paths, real LangGraph tool loops, raw-string embeddings,
isolated Qdrant storage and configuration rejection with mocked HTTP. They are
not live vendor benchmarks.
