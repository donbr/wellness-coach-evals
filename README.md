# Wellness Coach Evals (DeepEval Playbook)

A modular, standalone Python repository teaching **LLM & Agent Evaluation and Error Analysis** using [DeepEval](https://deepeval.com), [LangGraph](https://langchain-ai.github.io/langgraph/), and [Qdrant](https://qdrant.tech/).

> **Core Mental Model:** An eval number is only worth acting on if it comes from **data you didn't pick**, a **judge you checked**, a **slice**, and an **interval**.

```text
data/goldens.json ─► coach/ (LangGraph RAG) ─► LLMTestCase ─► eval_lib/ metrics ─┬─► slice by topic
   (+ Synthesizer)                                                               ├─► bootstrap 95% CI
                                                                                 ├─► pytest gate (threshold=1.0)
                                                                                 └─► saved JSON/Markdown report
```

## Quickstart

```bash
uv sync
cp .env.example .env   # uncomment ONE provider block (OpenAI, Gemini/Vertex AI, or OpenRouter :free)
```

> **One `.env` for all examples:** Pick **one** provider block in `.env` — OpenAI, Google Gemini/Vertex AI, or OpenRouter `:free` — and run `examples/01..05` directly. DeepEval native env vars (like `USE_GEMINI_MODEL=YES` + `GEMINI_MODEL_NAME`) are also supported.

### Models Investigated

| Provider | Agent (`AGENT_MODEL`) | Judge (`JUDGE_MODEL`) | Embeddings (`EMBED_MODEL`) | Notes |
| --- | --- | --- | --- | --- |
| **OpenAI** *(default)* | `openai:gpt-5.6-sol` | `openai:gpt-5-mini` | `openai:text-embedding-3-small` | Original curriculum baseline defaults. |
| **Google Gemini (Vertex AI)** | `google_genai:gemini-4-hydrogen` | `google_genai:gemini-4-neon` | `google_genai:gemini-embedding-2` | Live-verified via Vertex AI ADC ([gemini-gcp.json](config/models/gemini-gcp.json)); `gemini-4-hydrogen` + `gemini-embedding-2` also verified with Confident AI tracing. |
| **OpenRouter (`:free`)** | `openrouter:nvidia/nemotron-3.5-lightning:free` | `openrouter:nvidia/nemotron-3.5-lightning:free` | `openrouter:nvidia/nemotron-3.5-embed-1b:free` | Zero-cost `:free` tier ([openrouter-free.json](config/models/openrouter-free.json)); see [OpenRouter Assessment](docs/gemini-deep-research/OpenRouter%20Free%20Models%20DeepEval%20Assessment.md) for trade-offs and `nvidia/nemotron-3-ultra-550b-a55b:free` notes. |
| **Decision / System One** *(Example 04 Jev)* | — | `TypeSafeModel` (`TYPESAFE_API_KEY`) or `OpenAIDecisionModel` | — | Separate typed decision backend for `JevEval` / `ConversationalJevEval`; not interchangeable with chat judges. |

### Run Tests

```bash
# Run all offline unit tests (no network, no Confident AI traces)
uv run pytest -m unit -v

# Filter by domain or provider (combinable with unit/integration/e2e)
uv run pytest -m "unit and safety" -v       # Deterministic red-flag CI gate
uv run pytest -m "unit and gemini" -v       # Offline Vertex AI contract checks
uv run pytest -m "unit and openrouter" -v   # Offline OpenRouter contract checks
uv run pytest -m "not integration" -v       # Fast local development
```

### Run Examples in Order (Free → Full)

1. **Deterministic CI Safety Gate (free, ~1s):**
   ```bash
   uv run pytest tests/test_safety_gate.py -v
   ```
2. **Echo/Oracle Baselines & Deterministic Gate:**
   ```bash
   uv run python examples/01_baselines_and_gates.py
   ```
3. **RAG Faithfulness (Default vs. Strict) & Agent Trajectory:**
   ```bash
   uv run python examples/02_rag_and_trajectory.py
   ```
4. **Multi-Turn Retention, Per-Topic Error Analysis & Bootstrap CIs:**
   ```bash
   uv run python examples/03_multiturn_and_slices.py
   ```
5. **Bounded Decisions (`JevEval`) & Branching Rubrics (`DAGMetric`):**
   ```bash
   uv run python examples/04_jev_and_dag.py
   ```
6. **`@observe` Agent Traces & Pairwise Prompt Comparison (`ArenaGEval`):**
   ```bash
   uv run python examples/05_observed_and_arena.py
   ```

> Want to see real outputs before spending API credits? Read [examples/sample_report.md](examples/sample_report.md).

## Optional: Budgeted Benchmarking Harness (Instructors / CI)

For hard per-run request caps, pacing, and JSONL wire ledgers in `reports/raw/`,
use [examples/providers](examples/providers/README.md) (`scripts/provider_examples.py --models config/models/<profile>.json`).
This optional harness ignores `.env` model overrides and injects budgeted clients
from `config/models/*.json` ([openrouter-free.json](config/models/openrouter-free.json)
and [gemini-gcp.json](config/models/gemini-gcp.json) are both runnable across
`judge`, `coach`, and `embedding`). See [config/README.md](config/README.md).

## Repository Layout

| Directory | Purpose | Primary Libraries |
| --- | --- | --- |
| `data/` | Approved wellness guides + versioned `goldens.json` | JSON / text |
| `coach/` | **System Under Test** — Qdrant retriever, tools, LangGraph agent | `langgraph`, `langchain-openai`, `qdrant-client` |
| `eval_lib/` | Modular evaluation library (datasets, judges, metrics, reporting) | `deepeval`, `numpy`, `pandas`, `tqdm` |
| `examples/` | Small, runnable scripts teaching one concept group each | `eval_lib`, `coach` |
| `tests/` | Fast `pytest` + `assert_test` CI safety gate (`threshold=1.0`) | `pytest`, `deepeval` |
| `docs/` | Concise guides on trade-offs, alternatives, and production patterns | Markdown |

## Concept & Alternative Guides (`docs/`)

- [01 — Mental Model: Defaults vs. What You Own](docs/01-mental-model.md)
- [02 — Judges & Alternatives: Deterministic, GEval, JevEval, DAG, Arena](docs/02-judges-and-alternatives.md)
- [03 — Standalone Async vs. Jupyter (`nest_asyncio` & Python 3.14)](docs/03-async-and-python-314.md)
- [04 — Tracing & RAG Fidelity (`CoachTrace` vs. `@observe`)](docs/04-tracing-and-rag-fidelity.md)
- [05 — From Scripts to CI & Production](docs/05-from-script-to-ci.md)
- [06 — Curriculum Task Mapping](docs/06-curriculum-mapping.md)

## Attribution & License

- Released under the [MIT License](LICENSE).
- **Special thanks & tip of the hat to [AI Makerspace](https://aimakerspace.io) and Dr. Dragos** — the Pocket Wellness Coach storyline, clinical safety framing, and progressive evaluation & error-analysis mental model in this repository are inspired by the AI Makerspace AI Engineering curriculum and Dr. Dragos's teaching on building rigorous, trustworthy evals.
- Built with [DeepEval](https://github.com/confident-ai/deepeval), [LangGraph](https://github.com/langchain-ai/langgraph), and [Qdrant](https://github.com/qdrant/qdrant).
