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
cp .env.example .env   # add OPENAI_API_KEY
```

### Run in Order (Free → Full)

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

## Attribution & License

- Released under the [MIT License](LICENSE).
- Educational storyline (the Pocket Wellness Coach, red-flag clinical safety framing, and progressive evaluation flow) is inspired by the **AI Makerspace AI Engineering** curriculum.
- Built with [DeepEval](https://github.com/confident-ai/deepeval), [LangGraph](https://github.com/langchain-ai/langgraph), and [Qdrant](https://github.com/qdrant/qdrant).
