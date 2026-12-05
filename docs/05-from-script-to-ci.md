# 05 — From Scripts to CI & Production

In production, you split evaluation by **cadence, cost, and lifecycle**—just like RAG separates offline ingestion from online generation.

## Three Distinct Lifecycles

1. **Offline Dataset Authoring (periodic, human-reviewed)**
   - Version curated cases in `data/goldens.json`.
   - Run `Synthesizer` (`eval_lib/datasets.py`) offline when source docs change, review a sample of generated cases, and commit approved goldens. Never mutate the benchmark mid-evaluation.
2. **PR / Commit Gate (every PR, free, blocking)**
   - Run `pytest tests/test_safety_gate.py -v` (`PatternMatchMetric`, `ExactMatchMetric`, `ToolCorrectnessMetric` with explicit `threshold=1.0`).
   - Fast, deterministic, zero flake—won't get disabled by the team.
3. **Nightly / Pre-Release Suite (LLM-judged, sliced, persisted)**
   - Run RAG faithfulness (strict), multi-turn retention, and custom domain judges (`GEval` / `JevEval` / `DAGMetric`) over the full dataset.
   - Persist a JSON/Markdown report (`eval_lib/reporting.py`) with model pins, per-topic slices, 95% bootstrap CIs, and worst traces for human review, and diff against the committed baseline before release.
