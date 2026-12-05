# 04 — Tracing & RAG Fidelity (`CoachTrace` vs. `@observe`)

## Score What the Agent Actually Saw

A common bug in RAG evaluation loops is re-running `retriever.invoke(question)` *outside* the agent to build `retrieval_context`:

1. **Duplicate cost:** You pay for embeddings and vector search twice per test case.
2. **Silent fidelity bug:** If the agent rewrote the search query—or skipped retrieval completely—evaluating `Groundedness` against `retriever.invoke(raw_question)` grades the answer against chunks the agent never read.

## Two Ways to Capture Real Contexts

1. **Lightweight `CoachTrace` (`coach/agent.py`):**
   - Extracts the exact chunks returned in `ToolMessage`s from `search_wellness_knowledge`.
   - Zero extra decorators, zero shared mutable state, works with any `LLMTestCase` metric (`examples/03_multiturn_and_slices.py`).
2. **Full `@observe` Tracing (`examples/05_observed_and_arena.py`):**
   - Decorates agent and tool functions with `@observe(type="agent")` and runs via `dataset.evals_iterator()`.
   - Unlocks trace-level metrics (`StepEfficiencyMetric`, `PlanAdherenceMetric`) and local trace inspection via `deepeval inspect`.

Use `CoachTrace` when you want minimal coupling to DeepEval; adopt `@observe` when you need full multi-step agent trajectory visibility.
