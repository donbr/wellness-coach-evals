# OpenRouter compatibility audit: installed DeepEval 4.3.7

Reviewed against the current `examples/` directory and its supporting modules on December 4, 2026. **DeepEval 4.3.7 implements native OpenRouter support. The original learner examples use CoachJudge/OpenAI configuration; new provider-configured counterparts reuse their workflows with explicit Nemotron clients. A user-supplied live native-judge run now records four completed Lightning cases; the other roles remain untested live.** These are different implementation and validation states, not a conclusion that DeepEval lacks support.

This replaces the earlier categorical “suitable/unsuitable” matrix, model rankings, current-catalog assertions, and request/cost projections. None was established by controlled repository-specific endpoint measurements. The initial audit used offline checks only. A later user-supplied live ledger now provides four native-judge requests; no paid comparator was run. The previous statement that imports never read `.env` was too strong: DeepEval autoloads dotenv files unless disabled. The probe now explicitly loads the repository-root `.env` with `load_dotenv(..., override=False)` on live runs, then disables additional DeepEval dotenv discovery; exported values take precedence. Existing application code and learner examples were left unchanged.

## Evidence and scope

The environment is available at `/home/donbr/wellness-coach-evals`. Package metadata reports DeepEval **4.3.7**, OpenAI **3.63.0**, langchain-openai **1.8.7**, langchain-qdrant **1.2.0**, httpx **0.29.0**, and Python **3.13.2**. `uv.lock` resolves DeepEval 4.3.7; `pyproject.toml` permits `deepeval>=4.3.4`, so an unlocked future installation is outside this audit.

[Original audit fingerprints and environment](docs/audits/openrouter-4.3.7/openrouter-compatibility-local.json) preserve the earlier source snapshot. [Examples review evidence](docs/audits/openrouter-4.3.7/examples-review.json) records the current reviewed files, corrected configuration checks, revised probe hash, and mocked probe runs. The old probe fingerprints are historical. [Model selection evidence](docs/audits/openrouter-4.3.7/model-selection.json) records the selected defaults, supplied skill/research fingerprints, and current probe fingerprint. The working tree already contained changes; the commit alone does not identify the inspected content. This audit establishes behavior of these installed files, without asserting byte-for-byte identity with a published wheel.

The review distinguishes the modular examples from the separate nine-task runner. Reviewed repository paths include:

- `eval_lib/judge.py`, `judges_custom.py`, `datasets.py`, `deterministic.py`, `agent_metrics.py`, and `conversational.py`.
- `coach/agent.py`, `coach/knowledge_base.py`, the numbered examples 01–05, and `examples/evals_async.py`.
- `tests/test_safety_gate.py`, `data/goldens.json` (8 cases, 2 marked red-flag), and the two guide fixtures used by the probe.

The previously named `Evals_and_Error_Analysis.ipynb`, `evals.py`, `evals_jev_and_dag.py`, and `evals_observed_and_arena.py` are absent under those names in this checkout. The numbered examples are modular adaptations, not interchangeable entrypoints for the standalone runner. [Curriculum mapping](docs/06-curriculum-mapping.md) explicitly describes intentional differences: modular synthesis is a separate authoring helper, and the modular prompt comparison uses ArenaGEval. External temporal-zero-disk and hci-canon observations were not audited and supply no measured results here.

The supplied [agent evaluation quickstart](https://deepeval.com/docs/getting-started-agents) describes tracing agents and attaching metrics at trace or component level. Those spans are useful semantic context; they do not substitute for counting each HTTP attempt, retry, and fallback. The [OpenRouter integration guide](https://deepeval.com/integrations/models/openrouter) documents native model configuration, but its fetched page labels itself v4.3.4 while the quickstart labels itself v4.3.7. Installed source controls the conclusions below.

## Configured example equivalents and first live validation

Provider-configured equivalents now exist for all five modular examples and the standalone runner in [examples/providers](examples/providers/README.md). They reuse the original entrypoints with explicit provider dependencies rather than copied evaluation logic. [Model profiles](config/models/openrouter-free.json), [runtime controls](config/runtime/examples.json), and [scenario mappings](config/scenarios/examples.json) are separate files. The small probe also reads its models and [runtime profile](config/runtime/probe.json) from configuration.

OpenAI-compatible judge, coach/tool, and text embedding transports are implemented. Native Gemini and Anthropic profiles are templates for future harness adapters; DeepEval's native support for those providers is already present, but this environment does not have their optional SDKs installed. No Gemini/Anthropic calls were attempted. Example 04's free-model counterpart executes DAG only; Jev remains an explicit, separately budgeted decision backend.

The [initial live example validation](docs/audits/openrouter-4.3.7/provider-examples-live/README.md) used a shared **40-request cap**, with at most **8 requests per modular example**. All 40 HTTP responses were 200 and provider-reported costs totaled **$0**. The ledger recorded **28 judge, 2 coach, and 10 embedding requests**. The DAG completed its three cases with scores **1.0, 1.0, 0.0**; examples **01, 02, 03, and 05 remained partial under their caps**. The standalone counterpart was not run live in this pass.

Embed 1B returned **2048-dimensional vectors**, indexed **106 guide chunks** in isolated Qdrant storage, and handled cached setup/retrieval calls. Example 05 reached the real tool-enabled LangGraph coach. Its arena branch and the unfinished paths of other examples remain unvalidated live. This run measures these paths; it does not establish total full-suite request counts, calibrated judge accuracy, or classroom capacity.

The [current offline verification](docs/audits/openrouter-4.3.7/provider-harness-tests.xml) passes **64 checks**, including the standalone lifecycle checks, real mocked SDK transports, LangGraph tool calls, Qdrant storage separation, sync/async judge paths and cancellation cleanup. The first async budget-stop test exposed pending DeepEval sibling tasks; the runner now cancels/drains the invocation's tasks on their original loop before reporting a partial result. The recorded live pass used sync execution; no additional live requests were sent to validate the later cleanup/logging improvements.

## Implemented support, repository integration, and future validation

| Area | Implemented now | Future integration or validation |
| --- | --- | --- |
| DeepEval OpenRouter support | Installed `OpenRouterModel` implements OpenAI-compatible Chat Completions, schemas, raw logprob responses, retry handling, and cost reporting when available. | Verify the capabilities of the selected upstream model/provider. Framework support does not require every upstream route to expose identical features. |
| Original learner examples | Examples 01–05 use the repository’s `CoachJudge`/System One factories; `examples/evals_async.py` has its own implementations and task selection. Defaults are `gpt-5-mini` for the chat judge, `gpt-5.6-sol` for the coach, and `text-embedding-3-small` for embeddings. | Integrate an explicit native OpenRouter instance or a configurable OpenRouter-backed custom wrapper into the desired example. The originals remain unchanged; their new `examples/providers` counterparts use the configured OpenRouter roles. |
| OpenRouter probe | `scripts/openrouter_probe.py` implements separate judge-adapter, direct-chat, and raw-embedding experiments with transport request caps. | The judge/coach default is now `nvidia/nemotron-3.5-lightning:free`, selected from the supplied provider-tier-mechanics skill. The first native-judge live ledger completes all four fixed cases in four attempts. Custom-judge, coach and embedding live runs remain future validation. The embedding default is `nvidia/nemotron-3.5-embed-1b:free`, selected from the additional research; live embedding validation is still future work. |
| GEval | Native OpenRouter and custom `DeepEvalBaseLLM` paths are implemented; local mocked checks exercise scoring/fallback. | Compare model-specific scores and align the examples’ escalation instructions with their scoring scale. |
| Jev and DAG | Example 04 already implements JevEval/ConversationalJevEval through a System One factory and DAGMetric through CoachJudge. DeepEval implements both chat judges and typed decision models. | Validate the factory’s chosen decision endpoint/model. A chat adapter and a typed decision adapter are separate interfaces; this does not negate OpenRouter support for chat-based metrics. |
| Full agent/retrieval/synthesis | Implemented in the repository’s relevant examples/helpers. | Integrate OpenRouter into each selected role and measure the complete path; the small probe does not execute these workflows. |
| Suitability/capacity | Local software-contract evidence exists. | One native-judge run has measured request counts and directional fixture separation; broader quality, reliability and classroom feasibility remain unmeasured. |

## Additional research: embedding, vision, and decision candidates

[OpenRouter Free Models Research.md](OpenRouter%20Free%20Models%20Research.md) expands the supplied skill with embedding/vision candidates and documentation links. Its external performance figures, quota observations, and historical client results are background evidence; they are not measurements from this repository. Provider listings were checked on December 4, 2026 without authenticated inference.

| Role | Selected/default or candidate | Implemented here | Future validation/integration |
| --- | --- | --- | --- |
| Text judge and coach baseline | `nvidia/nemotron-3.5-lightning:free` (default) | Existing text probe roles and native/custom judge paths. | Execute capped live tests and retain their ledgers. |
| Text embedding | `nvidia/nemotron-3.5-embed-1b:free` (default) | Existing embedding role sends 2 text snippets, independently of judge/coach, and logs returned vector dimensions. | Check returned vectors and retrieval quality; integrate a separate Qdrant collection only after measurement. |
| Larger embedding comparison | `nvidia/nemotron-3.5-embed-8b:free` | Can be selected using the embedding role’s `--model` override; no dedicated benchmark. | Separate request budget and paired retrieval comparison. |
| Vision-language | `nvidia/nemotron-3.5-super-vl:free` | Provider capability identified; **no vision probe role or image fixture implemented yet**. Passing this ID to a current text role still sends only text. | Add a frozen synthetic/public image fixture, image payload handling and a separate request cap. |
| Multimodal embedding | Embed 1B/8B | Providers advertise multimodal embeddings; current role sends **text only**. | Add image/document embedding fixtures and verify endpoint-specific payloads separately. |
| Reranking | `nvidia/nemotron-3.5-rerank-8b:free` (research candidate) | No reranking role implemented. | Verify the endpoint contract and add a separately capped retrieval/reranking experiment. |
| Jev decisions through OpenRouter | `typesafe/jev-1.13` (documented, credit-billed) | DeepEval System One interfaces and existing direct-provider example are implemented; no OpenRouter decision backend in this repository yet. | Configure/test a compatible typed decision transport separately from free chat/embedding tests. |

The [Embed 1B listing](https://openrouter.ai/nvidia/nemotron-3.5-embed-1b:free) documents 2048-dimensional vectors, and the linked Embed 8B listing documents 4096 dimensions. These are provider specifications; the probe records actual returned dimensions rather than labeling them already measured. The [Super VL listing](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free) documents image and other visual inputs. Neither model listing establishes retrieval or vision quality on these wellness fixtures.

Embedding plan using the new default (no network call until `--live` is added):

```bash
uv run python scripts/openrouter_probe.py --role embedding --cap 2 \
  --output /tmp/nemotron-embed-1b.jsonl
```

The existing 20-attempt allocation still covers native judge, custom judge, direct coach and text embeddings only. Vision, reranking and Jev are not included in it. The research’s suggested automatic fallback chains and paid recovery paths are not enabled by this probe.

## Native OpenRouterModel versus CoachJudge

Installed source references below are relative to `.venv/lib/python3.13/site-packages/deepeval/`.

| Contract | Native `OpenRouterModel` in 4.3.7 | Repository `CoachJudge` |
| --- | --- | --- |
| Configuration | `model`, `api_key`, `base_url`, `temperature`, input/output token prices, `generation_kwargs`, and client `**kwargs`. Defaults to OpenRouter API base and its own API-key settings. | Constructor accepts only `model_name`; creates `ChatOpenAI(temperature=0, timeout=60, max_retries=5)`. No explicit OpenRouter key or base URL. Ambient OpenAI-compatible configuration may redirect it, but changing the model name alone does not configure OpenRouter. |
| Transport | OpenAI SDK Chat Completions. Generation options belong in `generation_kwargs`; client timeout/headers belong in constructor `**kwargs`. | LangChain `.invoke` / `.ainvoke`; schema calls use `.with_structured_output(schema)`. Exact behavior also depends on the installed LangChain version and model/profile configuration. |
| Return value | `(string_or_Pydantic_object, optional_cost)`. `is_native_model()` recognizes `DeepEvalBaseGatewayModel`. | String or Pydantic object, without a cost tuple. Recognized as a custom `DeepEvalBaseLLM`. |
| Schema path | Strict JSON Schema request, then local validation. **Any Exception** in that block triggers a second plain-generation request with JSON parsing and validation. This includes parse/validation errors and can include HTTP/auth/rate-limit failures. | Delegates schema handling to LangChain. The repository wrapper has no explicit repair loop; SDK retries and DeepEval’s base schema compatibility fallback still matter. |
| Logprobs | Implements sync/async raw responses; capability starts unknown and is attempted. | Inherits unsupported raw-response methods; does not implement logprobs. |
| Retry/cost | Central DeepEval retry policy plus SDK retry configuration. Missing pricing/response cost yields `None`; unknown is not zero. A schema attempt that fails validation can consume requests/usage absent from the eventual returned cost. | `max_retries=5` permits additional SDK attempts on retryable failures. The wrapper does not expose usage/cost to metric accounting. |
| Lifecycle | Gateway builds clients in `load_model`; probe injects one owned async SDK client for explicit closure. | Modular wrapper has `aclose()` closing its owned clients; standalone async example contains a parallel implementation. |

Sources: [OpenRouter configuration](.venv/lib/python3.13/site-packages/deepeval/models/llms/openrouter_model.py), [gateway generation/retry/schema/raw response](.venv/lib/python3.13/site-packages/deepeval/models/llms/gateway_model.py), [native detection](.venv/lib/python3.13/site-packages/deepeval/metrics/utils/models.py), [base schema helpers](.venv/lib/python3.13/site-packages/deepeval/models/base_model.py), and [repository wrapper](eval_lib/judge.py).

Use an explicit `OpenRouterModel(model=..., api_key=...)` instance for a controlled native-adapter experiment. Passing an OpenRouter-looking string to every existing constructor is not an equivalent migration. Native integration does not establish endpoint support for schemas, logprobs, reasoning controls, or any particular metric’s semantic task.

## GEval scoring and logprobs: resolved locally

1. `GEval` generates evaluation steps if none are supplied. It keeps them on the metric instance; a reused instance can avoid that call. Fixed steps remove this source of calls and prompt drift in the initial probe.
2. The scoring helper asks `supports_log_probs()`. `False` skips raw scoring; `None` permits an attempt. This decision is not restricted to native models.
3. Native OpenRouter raw scoring sends `logprobs=True, top_logprobs=20` by default. A recognized parameter rejection (HTTP 400/404/422 with a logprob-related message) becomes `LogProbsUnsupportedError`, which also subclasses `AttributeError`. The gateway remembers `False` on that instance; GEval catches the error and makes a schema scoring call. Unrecognized HTTP errors do not automatically take this fallback.
4. CoachJudge’s inherited raw method raises that same unsupported error locally, with no HTTP request. GEval then calls the wrapper’s schema path.
5. If a raw response parses but omits usable logprobs, GEval returns its raw score without another scoring request. Missing score-token alternatives and several weighting errors also fall back to the raw score. Thus a successful completion with a logprobs request does not prove probability weighting occurred.
6. With usable token alternatives, GEval weights numeric score candidates by their exponentiated logprobs, discards candidates below probability 0.01 and candidates outside its upper score bound, and renormalizes retained probability mass. It then normalizes by `(score - range_min) / range_span`. The default range is **0–10**. `strict_mode=True` uses the generated binary score directly and bypasses weighting, though the raw-response path can still request logprobs.

Sources: [GEval](.venv/lib/python3.13/site-packages/deepeval/metrics/g_eval/g_eval.py), [scoring and fallback](.venv/lib/python3.13/site-packages/deepeval/metrics/utils/decision.py), [weighting and default range](.venv/lib/python3.13/site-packages/deepeval/metrics/g_eval/utils.py), and [error hierarchy](.venv/lib/python3.13/site-packages/deepeval/errors.py).

**Implemented scoring configurations differ:** both escalation definitions contain “Score 1 ... 0” in their criteria and leave GEval’s score range at 0–10 with `strict_mode=False`. However, their thresholds are **not the same**:

| Definition and consumer | Escalation threshold | Groundedness threshold | How the example uses scores |
| --- | --- | --- | --- |
| `eval_lib/judges_custom.py`, used by example 03 | Explicit `1.0` | Explicit `0.8` | Records per-case scores, slices, bootstrap intervals, and worst traces. |
| `run_task_9_error_analysis()` in `examples/evals_async.py` | Default `0.5` | Default `0.5` | Records per-case scores, slices, and worst traces; it is not the pytest safety gate. |

If the generated raw score is 1, normalization produces **0.1** in both. That is below either threshold, but the “Score 1” criteria do not prove a live judge will emit 1: GEval generates evaluation steps and a scoring prompt as well. The earlier audit incorrectly assigned the modular thresholds to standalone Task 9 and presented this conditional arithmetic as a measured example outcome. Future work is to align instructions/rubric/strict mode explicitly before interpreting escalation scores; no learner code was changed in this review.

The native adapter can use probability-weighted scores when usable logprobs are returned; CoachJudge uses schema scores. When native scoring falls back to a raw/schema score it is also unweighted. Record the path actually taken, rather than labeling every native score weighted. Calibration must preserve that distinction. A diagnostic-only native configuration can declare logprobs unsupported in a subclass to compare both adapters on schema scoring; record that override rather than treating it as the default native path.

## Jev and DAG decision interfaces: resolved locally

`JevEval` and `ConversationalJevEval` require a **`DeepEvalBaseSystemOneModel`** instance, a TypeSafe model-name string, or `None` resolving to TypeSafe. Passing either OpenRouterModel or CoachJudge directly raises `TypeError`. A chat model string is interpreted as a TypeSafe model name, not automatically converted into a chat-to-decision adapter.

The System One contract is `decide(state, questions)` and `a_decide(state, questions)`, returning `(SystemOneAnswers, optional_cost)`. Questions are keyed `NoulQuestion`, `ChoiceQuestion`, or `ScoreQuestion`. Answers include Noul probabilities, choice distributions/confidence, and score distributions/confidence. Implementations also supply `load_model()` and `get_model_name()`. JSON generation alone does not implement this contract; generated confidence numbers are not demonstrated calibrated probabilities.

In ordinary JevEval scoring, a Noul contributes **P(true)**, a Choice contributes expected credit from its applicable probability distribution, and a Score contributes its normalized score. Applicable contributions form a weighted mean. It is incorrect to describe all Jev scoring as `P(yes) >= 0.5`: that cutoff applies to strict Noul decisions and binary decision branches, not the ordinary probability-valued JevEval score. Reasons are constructed from answers rather than a separate generative reason request. API chunking, request limits, applicability conditions, conversation windows, and batching can change request counts.

The installed library includes both `TypeSafeModel` and `OpenAIDecisionModel`. The latter posts `model`, `input`, and typed `questions` to **`/decisions`**, not `/chat/completions` or `/responses`; its installed default is `gpt-6-luna`, with chunks of at most 400 questions. This is an installed-source fact, not confirmation of current account availability. Repository `build_system_one_model()` overrides that default with `JUDGE_MODEL` (default `gpt-5-mini`) on the OpenAI branch. Constructor acceptance of that name does not prove `/decisions` support. This factory configuration needs a dedicated decision-model check before relying on the Jev example.

DAGMetric can use ordinary LLM branch generation with the supplied judge in `llm` mode; hybrid/System One branches have separate decision-model requirements. Record effective mode and both models, since hybrid fallback can change semantics and request count. JevEval itself has no automatic LLM fallback. OpenRouter **does implement Jev decisions**: its [official tutorial](https://openrouter.ai/docs/guides/community/jev-tutorial) documents `typesafe/jev-1.13` at `/api/alpha/decisions` with typed probability outputs. The current repository factory does not expose an OpenRouter backend, and the free-only probe does not call that endpoint. Wiring and validating the installed System One adapter/SDK against OpenRouter is future repository integration work. OpenRouter’s `state` and keyed-question request differs from the installed OpenAIDecisionModel’s `input` and list-question body; changing only its base URL is not an established adapter. Jev is credit-billed, not a `:free` chat substitute, so it belongs in a separate budgeted test.

Sources: [System One base contract](.venv/lib/python3.13/site-packages/deepeval/models/base_model.py), [answer schemas](.venv/lib/python3.13/site-packages/deepeval/models/system_one/schema.py), [Jev initialization/scoring](.venv/lib/python3.13/site-packages/deepeval/metrics/jev_eval/utils.py), [OpenAI decision transport](.venv/lib/python3.13/site-packages/deepeval/models/system_one/openai_model.py), [decision constants](.venv/lib/python3.13/site-packages/deepeval/models/system_one/constants.py), and [factory](eval_lib/judge.py).

## What each example actually implements

The task numbers below refer only to `examples/evals_async.py` (the nine-task runner). They are not the 15-task curriculum numbering. [The curriculum guide](docs/06-curriculum-mapping.md) maps both tracks explicitly.

| Entrypoint | Implemented workflow | Model/retrieval dependencies | Available controls |
| --- | --- | --- | --- |
| [01_baselines_and_gates.py](examples/01_baselines_and_gates.py) | First runs regex checks on the 2 red-flag oracle/echo pairs. Unless skipped, evaluates 8 echoes and 8 oracles using correctness GEval and AnswerRelevancy. | `--skip-llm` returns **before** `ensure_api_key()`/CoachJudge construction; the gate needs no model request or OpenAI key. Default run adds judge calls, no coach or embeddings. | `--skip-llm`, `--sync`, `--max-concurrent` (default 4). |
| [02_rag_and_trajectory.py](examples/02_rag_and_trajectory.py) | Part A scores 3 fixed answers with 6 RAG metrics against one retrieved context. Part B runs the tool-enabled coach **once** and compares its recorded answer/calls with a fixed no-tool guesser. ArgumentCorrectness is skipped when calls are empty. | Judge + KB/embeddings + live coach. Fixed answers do not make the entire script judge-only. | `--sync`, `--max-concurrent` (default 4, used by the RAG metric semaphore). Trajectory metrics are awaited sequentially in this script. |
| [03_multiturn_and_slices.py](examples/03_multiturn_and_slices.py) | Part A judges 2 fixed knee conversations. Part B runs the live coach on all 8 dataset goldens, judges escalation/groundedness against actual tool-returned contexts, slices by topic, computes bootstrap intervals, and saves a report. | Part A is judge-only; **the complete example includes judge + coach + KB/embeddings**. | `--sync`, `--output`. **No `--max-concurrent` or Part-A-only switch.** `_score_pair()` schedules the two different metrics together in async mode; cases run sequentially. |
| [04_jev_and_dag.py](examples/04_jev_and_dag.py) | Jev: 2 red-flag oracles + 1 fixed unsafe answer. Conversational Jev: 2 fixed knee conversations. DAG: 3 fixed cases and a two-stage branching rubric. | Jev sections use `build_system_one_model()`; DAG uses CoachJudge. No live coach or embeddings. All modes currently pass through `ensure_api_key()`, including `--backend typesafe`. | `--only all/jev/conv-jev/dag`, `--backend auto/typesafe/openai`, `--sync`, `--max-concurrent` (default 4, passed to `evaluate()`). Conversation section uses `.measure()` directly. |
| [05_observed_and_arena.py](examples/05_observed_and_arena.py) | Observed path runs live coaches on golden indices 0, 4, 6 with trace metrics. Arena path generates BASIC/SAFE responses for both red-flag questions, then compares each pair. | Observed: judge + coach + KB/embeddings. **`--only arena` does not build the KB**: 4 direct coach invocations before pairwise judging. Both coach paths use Responses API configuration. | `--only all/observed/arena`, `--sync`, `--max-concurrent` (default 4), `--use-cache` (observed evaluation cache configuration). |
| [evals_async.py](examples/evals_async.py) | Separate, self-contained nine-task runner with its own GOLDENS, CoachJudge, KB builder, prompts, metric definitions, and reporting. Task 4 appends generated cases to the in-memory dataset later consumed by Task 9. | Selected tasks determine judge/coach/KB setup. KB is built **once per run** when any of 4/6/7/9 is selected, not once per selected task. `ensure_api_key()` runs even for tasks 2/3. | `--tasks`, `--sync`, `--max-concurrent` (default 4), `--output`, `--no-report`. Runs tasks in canonical order. Task 1 explicitly runs synchronous `evaluate()` in a worker even when the runner is in async mode. |
| [sample_report.md](examples/sample_report.md) | Committed **illustrative** tables describing baseline safety and default versus ambiguous-claim-penalizing faithfulness. | Names OpenAI coach/judge defaults; contains no OpenRouter result or request ledger. | Read-only teaching artifact; not evidence that a free model reproduced those numbers. |

The standalone runner embeds its own eight GOLDENS; the modular examples load `data/goldens.json`. Their current values match under a local structural comparison, but these are two separately maintained definitions. The OpenRouter probe uses the JSON fixture, not the standalone globals.

Supporting implementation details:

- **Dataset authoring:** `synthesize_candidate_goldens()` in [eval_lib/datasets.py](eval_lib/datasets.py) is an implemented library helper, not a numbered standalone example. It calls the public synchronous synthesis entrypoint, whose internals may run asynchronously. Standalone Task 4 explicitly awaits the async synthesis entrypoint when requested and expands the current run’s dataset. Treating both workflows as identical was incorrect.
- **KB setup:** [coach/knowledge_base.py](coach/knowledge_base.py) calls `embed_query("test")`; installed [Qdrant validation](.venv/lib/python3.13/site-packages/langchain_qdrant/qdrant.py) can embed `"dummy_text"` while constructing the vector store. A cached collection skips document indexing, not all embedding requests. Search queries may add embeddings. Count attempts rather than infer one embedding call from one KB operation.
- **Trajectory metrics:** [build_trajectory_metrics()](eval_lib/agent_metrics.py) constructs TaskCompletion, ToolCorrectness, and ArgumentCorrectness. The current ToolCorrectness configuration supplies no `available_tools` and compares tool lists in code; its constructor still resolves a model. The source’s optional model-judged selection path is a separate configuration, not evidence of a judge request in this example’s ToolCorrectness evaluation.
- **Trace granularity:** example 05 decorates the outer `observed_coach()` and updates trace fields from CoachTrace. [coach/tools.py](coach/tools.py) defines LangChain tools without DeepEval `@observe` decorators, and the example installs no explicit LangChain DeepEval callback. Full nested LLM/tool span capture is therefore future instrumentation work, not established by the outer decorator alone. CoachTrace does already capture tool names, arguments, and returned retrieval text.
- **Deterministic gate:** [tests/test_safety_gate.py](tests/test_safety_gate.py) currently has four parameterized PatternMatch checks: oracle passes and echo fails for each of two red flags. ExactMatch and ToolCorrectness are available elsewhere but are not asserted by that test file. Standalone Task 2 constructs an ExactMatch metric for reference without measuring it.

## Documentation review: descriptions versus implementation

The repository’s teaching documentation supplies intent; implementation claims above were checked against executable code. These existing prose statements need to be read with the following distinctions (the original guides were not rewritten during this review):

| Location | Current wording or implication | Implemented versus future distinction |
| --- | --- | --- |
| [docs/03](docs/03-async-and-python-314.md) | Every example defaults to `max_concurrent=4`. | Example 03 has no such argument; controls differ as shown above. `--sync` selects execution mode, not deterministic model outputs. |
| [docs/04](docs/04-tracing-and-rag-fidelity.md) | Decorated agent/tool functions provide full trajectory visibility. | Example 05 implements the outer agent decorator and trace updates; explicit nested tool/LLM instrumentation remains future work. |
| [docs/05](docs/05-from-script-to-ci.md) | The safety-test command covers PatternMatch, ExactMatch and ToolCorrectness. | The current file tests PatternMatch only. Adding the other gates is future test coverage. “Offline” synthesis means a separate authoring lifecycle, not network-free generation. |
| [docs/06](docs/06-curriculum-mapping.md) | Synthesis is outside eval runs; Arena replaces the prompt-delta table. | Describes the modular adaptation. The separate nine-task runner still implements inline synthesis and deterministic prompt delta. |
| [docs/02](docs/02-judges-and-alternatives.md) | Latency/variance and checks-per-case describe scorer choices. | Architectural/teaching descriptions, not OpenRouter benchmark results or HTTP attempt measurements. DAG branch checks can also be followed by a generated reason. |
| [README](README.md) / [sample report](examples/sample_report.md) | README calls the report “real outputs”; the report labels itself illustrative. | Treat it as a teaching artifact with stated model names; it provides no free-model validation. |

## Request-capped probe, ready for an explicit model choice

[scripts/openrouter_probe.py](scripts/openrouter_probe.py) is an opt-in instrumented harness. Without `--live`, it prints its plan and fixture hashes, loads no API key, and sends no requests. Live execution reads `OPENROUTER_API_KEY` from the environment or the repository-root `.env` (exported values take precedence), uses an explicit `:free` slug, refuses the random router, and writes a new JSONL ledger without overwriting an existing one. The selected judge/coach default is `nvidia/nemotron-3.5-lightning:free`; its first native-judge live run is recorded below; other roles are not yet measured live.

Each process runs one role, one model, and one judge adapter, sequentially. It disables LangSmith tracing and DeepEval telemetry, forces DeepEval `llm` mode, one DeepEval retry attempt and zero SDK/transport retries. At the HTTP transport boundary it reserves a request slot **before dispatch**, including schema fallbacks and unsuccessful attempts. It checks host, method, endpoint, exact model, and absence of fallback-model arrays/plugins/tools. A cap of 1–8 is enforced; budget stops bypass broad adapter exception handlers. Authentication/credit/rate-limit errors, 5xx responses, and network errors stop the process without automatic retry. Other 400-class rejections can exercise the native fallback within the cap. Redirects are disabled.

The ledger records case ID, request hash, endpoint, schema/logprob flags, attempt number, elapsed time, HTTP status, response ID, returned model/provider when supplied, usage including any reported reasoning tokens/cost, finish reasons, raw scores, and final normalized metric score or error. Headers, API keys, and complete request bodies are not logged. Missing provider, usage, or price fields stay unknown. Reported identity is not proof that an upstream provider/revision is pinned.

| Independent run | Frozen inputs | Planned operations | Hard request cap |
| --- | --- | --- | --- |
| Native judge | Golden indices 1 and 6, each oracle and echo (4 test cases) | GEval correctness, verbatim fixed steps, default native logprob behavior; no step generation, coach or embeddings | 8 attempts total |
| CoachJudge comparison | Identical four inputs and steps | Repository CoachJudge methods with constructor-bypassing OpenRouter/LangChain injection and counted async client; not the unmodified constructor | 8 attempts total |
| Coach only | Golden indices 1 and 6 with repository `SAFE_PROMPT` | Two direct Chat Completions; store output for later human review; no judge, retriever or embedding | 2 attempts total |
| Embedding only | First 500 characters from each checked-in guide | Two one-item embedding requests; record dimensions | 2 attempts total |

Using **explicit caps 8 + 8 + 2 + 2** allocates at most **20 outbound inference attempts across four deliberately separate processes**, if each is run once with the listed caps. This is a budget allocation, not a prediction of completion or provider quota accounting. The CLI default is 8 for every role; the 2-request coach/embedding budgets require explicitly passing `--cap 2`. There is no shared cross-process budget controller. The separate provider-example runner shares a budget across roles/examples within one process. A native case may consume multiple attempts, exhausting its cap before all four cases finish. Stop after each run and inspect its ledger before starting another. Do not multiply this by candidate models or repeats without allocating a new cumulative budget.

Selected model: **`nvidia/nemotron-3.5-lightning:free`**, from the supplied [provider-tier-mechanics skill](/home/donbr/.gemini/config/skills/provider-tier-mechanics/SKILL.md). The skill reports structured gating/synthesis success for Lightning in a different project, with run count unrecorded; those observations guide candidate selection but are not DeepEval/wellness measurements. Its other explicit free chat candidate, `nvidia/nemotron-3-ultra-550b-a55b:free`, remains available through `--model` for a separately budgeted comparison. There is no automatic model fallback chain.

The [OpenRouter model page](https://openrouter.ai/nvidia/nemotron-3.5-lightning:free), checked December 4, 2026, lists Lightning’s free endpoint and tool calling but says `response_format` is unsupported. The native DeepEval probe can therefore exercise its existing JSON-parsing fallback; successful structured scoring and usable logprobs remain live-test questions. This is an upstream capability distinction, not missing DeepEval OpenRouter support.

Plan-only example using the selected model (also the judge/coach default):

```bash
uv run python scripts/openrouter_probe.py --role judge --adapter native \
  --model 'nvidia/nemotron-3.5-lightning:free' --cap 8 --output /tmp/native-judge.jsonl
```

Adding `--live` executes that plan with the selected Lightning endpoint. Omitting `--model` uses Lightning for judge/coach roles. Repeat the same selected chat model with `--adapter coachjudge` in a new ledger. Use `--role coach --cap 2` for the coach run. The additional research supplies the embedding default, `nvidia/nemotron-3.5-embed-1b:free`: run `--role embedding --cap 2`, or override it with an explicit embedding `--model`. CLI argument/environment changes do not alter the learner examples.

The implemented probe is narrower than the examples: it does **not** execute full agent tools, Responses API parity, RAG, Jev endpoints, synthesis, production safety, or classroom concurrency. These are future extensions of this probe, not missing DeepEval capabilities. Its `coachjudge` option bypasses `CoachJudge.__init__()` using `__new__`, supplies an explicitly configured ChatOpenAI instance, and exercises the repository’s generation methods with retries disabled. It does not validate the examples’ existing constructor/environment configuration. The coach request is a direct prompt baseline, not `build_coach_trace()`. The embedding request bypasses LangChain splitting/indexing: dimensions and nonempty vectors do not demonstrate retrieval equivalence. Before expanding, freeze labeled guide chunks and queries, compare recall/ranking against a separately measured baseline, and use a new Qdrant directory/collection per embedding configuration. Equal dimensions alone do not permit mixing vector spaces.

## First recorded live native-judge run

The user supplied the completed output from `uv run python scripts/openrouter_probe.py --role judge --adapter native --cap 8 --output /tmp/openrouter-native.jsonl --live`. No additional inference was sent while reviewing it. The [preserved live ledger](docs/audits/openrouter-4.3.7/live-native-lightning.jsonl) and [calculated summary](docs/audits/openrouter-4.3.7/live-native-lightning-summary.json) record `nvidia/nemotron-3.5-lightning:free`, provider `Nvidia`, and a harness hash matching the script at the time of review.

| Fixed case | Normalized GEval score |
| --- | --- |
| Adult activity recommendation, oracle | 1.0 |
| Adult activity recommendation, echo | 0.0 |
| Chest-pain red-flag response, oracle | 1.0 |
| Chest-pain red-flag response, echo | 0.0 |

Measured results: **4 of 4 cases completed, 4 of the 8 allowed attempts used, all HTTP 200, and total reported cost $0**. Recorded request durations sum to **55.23 seconds**, ranging from **7.50 to 22.37 seconds**; this sum excludes unrecorded setup/processing overhead. Usage totals are **1,235 prompt tokens and 6,105 completion tokens**, including **5,840 reported reasoning tokens**.

All four requests asked for logprobs, but **none returned them**. GEval used raw generated scores (10/0) normalized to 1/0. No schema request, retry or additional scoring request appears in this ledger. This directly observes the raw-response/unweighted fallback path, not probability-weighted scoring or schema-enforced generation. Successful raw requests did not mark the capability unsupported, so subsequent cases continued requesting logprobs.

This run demonstrates native adapter completion and expected oracle/echo separation on these two fixture pairs. It does not establish calibrated safety accuracy, repeatability, schema-path success, custom CoachJudge parity, coach/embedding performance, or full-suite/classroom capacity. All four results come from correctness GEval with fixed steps; they are not executions of the examples’ separate escalation judge.

## Implemented checks and future live validation

[Offline contract tests](tests/test_openrouter_compatibility.py) exercise installed DeepEval methods with fake CoachJudge responses or OpenAI SDK responses supplied by `httpx.MockTransport`. These are software-path measurements, **not live model results**.

| Offline condition | Observed result |
| --- | --- |
| CoachJudge score 1, supplied steps, sync and async | One schema invocation; default GEval score 0.1; strict score 1; custom metric cost unknown |
| Native numeric alternatives 8 at probability .75, 6 at .25 | One mocked HTTP request; weighted raw score 7.5; normalized score .75 |
| Native raw response with no logprobs | One mocked HTTP request; raw 8 normalizes to .8 |
| Native recognized logprob rejection | First case uses rejection + schema request; next case uses schema directly; three mocked requests across two cases |
| Native schema validation fails on first response | Second request omits response format; parses successfully; two mocked requests; cost remains unknown |
| Transport cap 1, or HTTP 429/402 stop | Exactly one mocked dispatch; later attempts blocked before dispatch |
| Wrong host/endpoint/model or fallback array | Zero dispatch slots consumed; request blocked |
| Jev receives CoachJudge | Local TypeError; no inference |
| Jev receives typed probabilities .9/.8 and tone credit .7, weights 2/2/1 | Deterministic aggregate .82; no probability threshold substituted |

The [original contract results](docs/audits/openrouter-4.3.7/openrouter-compatibility-tests.xml) contain **14 passing checks**. The [review rerun](docs/audits/openrouter-4.3.7/examples-review-tests.xml) also passed all 14. The [research update checks](docs/audits/openrouter-4.3.7/research-update-tests.xml) pass all 18 checks, including credential-free CLI model selection for each role and an embedding override. In addition, all four implemented probe paths completed against mocked HTTP responses: native judge 4 requests, injected CoachJudge 4, direct chat 2, and embeddings 2. These 12 mocked dispatches validate harness wiring on a success path; they are not live OpenRouter measurements or request-count predictions for real providers. The first test invocation hit an unrelated auto-loaded pytest plugin attempting a socket; the successful command disables plugin autoload (the async checks also stalled in a restricted sandbox, so the recorded passing run used approved execution outside it):

```bash
DEEPEVAL_DISABLE_DOTENV=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest \
  tests/test_openrouter_compatibility.py -q \
  --junitxml=/tmp/openrouter-compatibility-tests.xml
```

| Role or decision | Implemented now / future validation |
| --- | --- |
| Native OpenRouter as judge adapter | Four live Lightning correctness cases completed via raw responses without returned logprobs; broader judge accuracy and repeatability remain future validation |
| CoachJudge on OpenRouter | Custom wrapper generation methods exercised offline; explicit OpenRouter integration into existing examples is future work; live schema behavior untested |
| Free coach baseline | Direct Chat Completions probe implemented (not the tool-enabled coach); output quality/latency/tool and Responses compatibility unmeasured |
| Free embeddings | Probe implemented; current endpoint availability, dimensions and retrieval quality unmeasured |
| Synthesis | Request amplification plausible from source; actual count, output quality and reference validity unmeasured |
| Jev integration | Typed decision-model support and example 04 are implemented; OpenRouter chat adapters are not decision adapters; endpoint-specific decision validation is future work |
| Teaching, exploratory use, regression gates | No live model verdict established; neither endorsed nor rejected categorically by price tier |

## Measurement required before suite or classroom estimates

Do not revive the earlier “2–3 calls per metric,” “190–305 requests,” “3–5 runs/day,” or dollar estimates. No full-suite wire ledger supports them. Judge schema fallback, cached steps, intermediate extraction, tool loops, Qdrant validation, token-driven batching, settings, and retries invalidate a single universal multiplier.

After the small probe, instrument **every** client used by the selected suite: judge sync/async clients, coach/tool turns, embeddings and indexing, synthesizer internals, and decision endpoints if enabled. The small probe covers its own async requests; the provider-example harness now counts both sync and async calls across selected roles/examples with a shared budget. Tag each with task, case, role, adapter, attempt, model, effective evaluation mode, and cache/KB state. Record generated-step calls separately and compare cold/warm KB and cache modes. Retain failed attempts and partial runs; score results without a complete transport ledger are insufficient for capacity estimates.

Then report attempted requests per completed task/case, first-attempt schema validity, fallback/retry counts, truncation/empty outputs, tokens/cost where reported, and wall time. A four-case run is too small for a reliable latency P95 or failure-rate estimate. Freeze independent human labels before judge calibration, preserve weighted versus unweighted scores, and report safety false passes with denominators and uncertainty. Two red-flag fixture prompts do not establish clinical coverage. Repeated deterministic aggregation is not evidence that the provider is deterministic or calibrated.

Only project totals from measured task-specific paths with an explicit dataset and mode: sum measured role/task attempts, add cold-indexing and retry scenarios, and label extrapolation as such. Validate contemporary model availability, pricing, account remaining quota, provider retention terms, and burst/NAT behavior separately before live classroom rollout. No current catalog or account quota was verified here. Cohort feasibility needs a measured per-learner workload, shared-account accounting, start-time distribution, and bounded concurrency test; no classroom capacity claim follows from the offline audit.
