# Running the OpenRouter compatibility probe

For configured versions of all the original examples, see
[provider examples](../examples/providers/README.md). Their runner shares one
request budget across selected workflows and uses the same model/runtime
configuration layers as this small probe.

[openrouter_probe.py](openrouter_probe.py) runs small, request-capped experiments using the installed **DeepEval 4.3.7**. It separates judge evaluation, direct coach responses, and text embeddings so their behavior and request usage can be inspected independently before expanding to the full examples or estimating classroom capacity.

DeepEval's native OpenRouter integration is implemented. This repository's probe and offline checks are implemented. **The first native-judge live run completed four fixed cases in four requests; custom-judge, coach and embedding live runs and broader quality/capacity validation remain future work**. The [assessment](../OpenRouter%20Free%20Models%20DeepEval%20Assessment.md) explains the source audit and the distinction between implemented workflows and future validation.

## Setup

Run these commands from the repository root:

```bash
cd /home/donbr/wellness-coach-evals
uv sync --locked
uv run python scripts/openrouter_probe.py --help
```

The probe checks for exactly DeepEval 4.3.7, including in plan mode. The other dependencies come from the repository environment. `--help` exits before checking versions or reading fixtures.

Models and operational controls now live separately in
[config/models/openrouter-free.json](../config/models/openrouter-free.json) and
[config/runtime/probe.json](../config/runtime/probe.json). Pass `--models` and
`--runtime` to select edited copies without changing the script. The runtime
profile controls HTTP timeout, token ceiling, temperature, request cap and
pacing; `--model` and `--cap` still override the selected role/model and cap.
The small probe remains OpenRouter-only. Provider-specific templates and the
implementation status of other adapters are documented in [config/README.md](../config/README.md).

Plan mode needs no credentials and does not load `.env`. For live execution, add your key to the repository-root `.env`:

```dotenv
OPENROUTER_API_KEY=your-openrouter-api-key
```

The probe calls `load_dotenv(ROOT / ".env", override=False)` before constructing clients. You can alternatively export the key in the shell; an exported value takes precedence over `.env`. For example, in Bash:

```bash
read -r -s -p 'OpenRouter API key: ' OPENROUTER_API_KEY
export OPENROUTER_API_KEY
printf '\n'
```

The probe disables DeepEval's additional dotenv discovery after explicitly loading the repository `.env`. You do not need `uv run --env-file .env`; a normal `uv run python ... --live` loads the key. An OpenAI key is not required for these probe runs.

## Preview before making requests

```bash
uv run python scripts/openrouter_probe.py \
  --role judge --adapter native --cap 8 \
  --output /tmp/openrouter-native.jsonl
```

Without `--live`, the command prints a JSON plan containing the selected model, role, adapter, request cap, dependency versions, and fixture/script hashes. It sends no requests, requires no key, and does not create the output file. `--output` is still a required CLI argument in this mode.

## Run one role at a time

Add `--live` to execute the previewed plan:

```bash
uv run python scripts/openrouter_probe.py \
  --role judge --adapter native --cap 8 \
  --output /tmp/openrouter-native.jsonl --live
```

Inspect that ledger before starting another run. The following commands are separate experiments with separate request budgets and output files:

```bash
# Compare the custom CoachJudge generation methods on the same frozen cases.
uv run python scripts/openrouter_probe.py \
  --role judge --adapter coachjudge --cap 8 \
  --output /tmp/openrouter-coachjudge.jsonl --live

# Generate direct coach responses without invoking a judge or embeddings.
uv run python scripts/openrouter_probe.py \
  --role coach --cap 2 \
  --output /tmp/openrouter-coach.jsonl --live

# Request text embeddings without invoking a coach or judge.
uv run python scripts/openrouter_probe.py \
  --role embedding --cap 2 \
  --output /tmp/openrouter-embedding.jsonl --live
```

Live execution refuses to overwrite an existing output file. Use a new filename for each repeat. Its parent directory must already exist; the script does not create directories. Live results are written to the JSONL ledger, so successful execution may produce little terminal output.

## Defaults and what each run measures

| Role / adapter | Default model | Work performed | Suggested cap |
| --- | --- | --- | --- |
| `judge` / `native` | `nvidia/nemotron-3.5-lightning:free` | Four correctness GEval cases: oracle and echo responses for golden indices 1 and 6. Uses native OpenRouterModel methods, fixed evaluation steps, and the logprob/scoring fallback paths. | 8 |
| `judge` / `coachjudge` | `nvidia/nemotron-3.5-lightning:free` | The same four cases through repository CoachJudge generation methods with an injected OpenRouter-configured ChatOpenAI client. Bypasses the ordinary CoachJudge constructor and disables retries. | 8 |
| `coach` | `nvidia/nemotron-3.5-lightning:free` | Two direct Chat Completions using the repository's `SAFE_PROMPT` and golden indices 1 and 6. Saves generated responses for review. | 2 |
| `embedding` | `nvidia/nemotron-3.5-embed-1b:free` | Two one-item embedding requests, using the first 500 characters of each guide. Records returned vector dimensions. | 2 |

The fixtures are [goldens.json](../data/goldens.json), [HealthWellnessGuide.txt](../data/HealthWellnessGuide.txt), and [MentalHealthGuide.txt](../data/MentalHealthGuide.txt). The plan records hashes of the current checked-in fixture files; compare these hashes across runs. It does not enforce an immutable historical fixture snapshot.

The coach role is a direct prompt baseline, not the LangGraph tool-enabled coach. The embedding role sends text only, does not build or alter Qdrant, and does not measure retrieval quality. The `coachjudge` comparison exercises custom wrapper methods, not the examples' original constructor configuration. Neither adapter's success would establish semantic judge accuracy.

## Select a different free model

Pass an explicit `:free` ID to override the role's default. For example, preview the larger embedding candidate from the research:

```bash
uv run python scripts/openrouter_probe.py \
  --role embedding --model nvidia/nemotron-3.5-embed-8b:free --cap 2 \
  --output /tmp/openrouter-embedding-8b.jsonl
```

The CLI validates the `:free` suffix. It does not query the catalog or validate that the model supports the selected role. The random `openrouter/free` router and paid model IDs are rejected; no automatic model fallback chain is configured.

Selection rationale and provider links are in the [assessment](../OpenRouter%20Free%20Models%20DeepEval%20Assessment.md) and [additional research](../OpenRouter%20Free%20Models%20Research.md). Provider capabilities and availability still require endpoint-specific validation.

## Request limits and stop behavior

`--cap` allows **1–8 HTTP attempts per process**, with a default of **8 for every role**. Pass `--cap 2` explicitly for the smaller coach and embedding budgets above. The transport counts attempts before dispatch, including rejected requests and schema fallbacks; one metric evaluation can consume multiple attempts.

Running the four commands once with caps 8, 8, 2, and 2 allocates at most **20 attempts**. There is no shared counter across processes or repeated runs and no account quota lookup. The runtime profile now applies 3.1-second pacing within each probe process. Independent processes still need coordinated budgets and pacing; this does not guarantee compliance with account or provider limits.

The probe uses zero SDK/transport retries and one DeepEval attempt. It disables LangSmith tracing and DeepEval telemetry. Network errors, HTTP 401/402/403/429, and 5xx responses stop further dispatch. Other parameter rejections can exercise native schema/logprob fallbacks within the cap. Judge metric exceptions are logged as `metric_error` and end that case loop. A budget stop can leave a run with fewer completed results than planned.

## Read the JSONL ledger

Each line is a JSON object. With `jq` installed:

```bash
# Summary, results, and failures.
jq -c 'select(.event == "total" or .event == "stopped" or .event == "metric_error" or .event == "metric_result" or .event == "coach_result" or .event == "embedding_result")' /tmp/openrouter-native.jsonl

# Per-attempt status, timing, model identity, usage, and finish reasons.
jq -c 'select(.event == "response")' /tmp/openrouter-native.jsonl
```

| Event | Interpretation |
| --- | --- |
| `plan` | Requested role/model, cap, versions, and fixture/script hashes. |
| `dispatch` | Attempt number, case, endpoint, request hash, schema mode, and requested logprob flag. |
| `response` | HTTP status, elapsed seconds, reported model/provider, usage, finish reasons, raw scores, and whether logprobs were present. Transport failures record an error class. |
| `metric_result` | Completed GEval result, normalized score, reason, and reported evaluation cost. |
| `coach_result` | Generated direct-chat output for later review. |
| `embedding_result` | Returned vector dimensions; vectors themselves are not saved. |
| `metric_error` / `stopped` | Failed metric or interrupted run; inspect these before interpreting any scores. |
| `total` | Number of dispatched attempts, including failures. It is not a completion verdict. |

A complete success path has four `metric_result` events for a judge run, two `coach_result` events for coach, or two `embedding_result` events for embeddings. Also inspect finish reasons, empty output, dimensions, and scores. A response with HTTP 200 alone does not establish useful output. Missing usage/cost fields mean unknown, not zero. Logprob presence alone does not prove weighted scoring occurred.

**Check the ledger even when the process exits successfully.** Caught budget/HTTP stops and logged metric failures can return exit status zero. Some uncaught exceptions produce a traceback; the ledger's `total` event is still attempted during cleanup.

Headers, keys, and full request bodies are not logged. Generated coach text and judge reasons are logged. Live requests send repository fixture content to OpenRouter and the upstream provider.

## Implemented checks and future coverage

The offline compatibility tests use mocked responses, not live models:

```bash
DEEPEVAL_DISABLE_DOTENV=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run pytest tests/test_openrouter_compatibility.py -q
```

These checks cover GEval scoring/fallback, Jev's typed interface, transport caps/stops, and role-specific model selection. They do not establish live endpoint quality or classroom feasibility.

Vision-language and image embeddings, reranking, Jev decision calls through OpenRouter, and suite/classroom capacity measurement remain future coverage. This small probe still omits tool-enabled coach traces and full RAG/synthesis; the separate [provider-configured example equivalents](../examples/providers/README.md) now expose those original workflows with counted clients. `nvidia/nemotron-3.5-super-vl:free` is a documented vision candidate; passing it to a current role does not create an image test. Jev requires a separate typed decision workflow and budget. Keep each new role's fixtures and request accounting separate.

The first configured-example live pass is recorded in [provider-examples-live](../docs/audits/openrouter-4.3.7/provider-examples-live/README.md): 40 attempts, reported $0 cost, one complete DAG and four capped partial workflows. It is separate from the earlier four-case native probe.
