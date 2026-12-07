# 06 — Curriculum Task Mapping

This guide maps the progressive evaluation tasks from the **AI Makerspace Evals & Error Analysis** curriculum (both the 15-task main session and the 9-task `v1` track) to the modular files in this repository, along with the additional DeepEval patterns added here.

## Task-by-Task Mapping

| Curriculum Task (15-Task Track) | `v1` Track | Location in This Repo | Status |
| --- | --- | --- | --- |
| **Task 1** — `evaluate()` on echo vs. oracle baselines | Task 1 | [`examples/01_baselines_and_gates.py`](../examples/01_baselines_and_gates.py) | Implemented |
| **Task 2** — Deterministic `PatternMatch` / `ExactMatch` | Task 2 | [`examples/01_baselines_and_gates.py`](../examples/01_baselines_and_gates.py), [`eval_lib/deterministic.py`](../eval_lib/deterministic.py) | Implemented |
| **Task 3** — Golden set as `EvaluationDataset` | Task 3 | [`data/goldens.json`](../data/goldens.json), [`eval_lib/datasets.py`](../eval_lib/datasets.py) | Implemented |
| **Task 4** — Grow dataset with `Synthesizer` | Task 4 | `synthesize_candidate_goldens()` in [`eval_lib/datasets.py`](../eval_lib/datasets.py) | Library helper (offline curation) |
| **Task 5** — Prompt delta on deterministic gate | Task 5 | Pairwise prompt comparison in [`examples/05_observed_and_arena.py`](../examples/05_observed_and_arena.py) | Extended via `ArenaGEval` |
| **Task 6** — RAG metrics (default vs. strict Faithfulness) | Task 6 | [`examples/02_rag_and_trajectory.py`](../examples/02_rag_and_trajectory.py), [`eval_lib/rag_metrics.py`](../eval_lib/rag_metrics.py) | Implemented |
| **Task 7** — Custom `GEval` judges (`Groundedness`, `Escalation`) | Task 9 | [`eval_lib/judges_custom.py`](../eval_lib/judges_custom.py), [`examples/03_multiturn_and_slices.py`](../examples/03_multiturn_and_slices.py) | Implemented |
| **Task 8** — Judge-vs-human agreement check | — | [`docs/01-mental-model.md`](01-mental-model.md) | Documented (great exercise to add!) |
| **Task 9** — Agent trajectory metrics | Task 7 | [`examples/02_rag_and_trajectory.py`](../examples/02_rag_and_trajectory.py), [`eval_lib/agent_metrics.py`](../eval_lib/agent_metrics.py) | Implemented |
| **Task 10** — Multi-turn `ConversationalTestCase` | Task 8 | [`examples/03_multiturn_and_slices.py`](../examples/03_multiturn_and_slices.py), [`eval_lib/conversational.py`](../eval_lib/conversational.py) | Implemented |
| **Task 11** — Error analysis: slice by topic + worst traces | Task 9 | [`examples/03_multiturn_and_slices.py`](../examples/03_multiturn_and_slices.py) | Implemented (with `CoachTrace` context fidelity) |
| **Task 12** — Compare two systems (LLM-judged) | — | [`examples/05_observed_and_arena.py`](../examples/05_observed_and_arena.py) (`ArenaGEval`) | Implemented via pairwise Arena |
| **Task 13** — Bootstrap 95% confidence interval | — | `bootstrap_ci()` in [`eval_lib/reporting.py`](../eval_lib/reporting.py), [`examples/03_multiturn_and_slices.py`](../examples/03_multiturn_and_slices.py) | Implemented |
| **Task 14** — `assert_test` CI gate + baseline diff | — | [`tests/test_safety_gate.py`](../tests/test_safety_gate.py), `RunReport` in [`eval_lib/reporting.py`](../eval_lib/reporting.py) | Gate + report implemented; baseline diff is an easy extension |
| **Task 15** — Stakeholder page (Clinical Safety Lead units) | — | [`docs/05-from-script-to-ci.md`](05-from-script-to-ci.md) | Documented (great exercise to add!) |

## Rationale for Intentional Differences & Gaps

- **Task 4 (`Synthesizer` as a library helper, not inside eval runs):** Just as RAG separates offline document ingestion from online generation, dataset synthesis belongs in an offline curation workflow rather than inside the evaluation loop. Running `Synthesizer` inline mutates the benchmark on every run and scores against unreviewed synthetic answers; `synthesize_candidate_goldens()` in [`eval_lib/datasets.py`](../eval_lib/datasets.py) is kept separate for offline generation and human review.
- **Task 5 (Upgraded to `ArenaGEval` instead of a regex prompt-delta table):** Modern frontier models (such as `gpt-5.6-sol`) frequently pass the deterministic escalation regex even on a bare `"{question}"` prompt (`100%` vs. `100%`), yielding no visible delta. Replacing that table with pairwise [`ArenaGEval`](../examples/05_observed_and_arena.py) preserves the prompt-iteration lesson while measuring meaningful differences in safety clarity and tone.
- **Task 8 (Judge-vs-human agreement documented rather than scripted):** This repository was factored from the 9-task `v1` track (which did not include Task 8), and judge calibration inherently depends on domain-specific human labels rather than a framework primitive. Adding a small fixture of hand-scored cases to measure judge-vs-human agreement is a great hands-on extension.
- **Tasks 14–15 (Baseline diff & stakeholder units):** The CI gate (`tests/test_safety_gate.py`) and durable JSON/Markdown `RunReport` are in place; diffing against a committed `baseline.json` and translating 0–1 scores into business units (e.g., weekly member counts) are deliberately left lightweight and domain-specific—see [`docs/05-from-script-to-ci.md`](05-from-script-to-ci.md).

## Additional Patterns Included Beyond the Curriculum

- **Bounded-decision judges (`JevEval`, `ConversationalJevEval`)** and **branching decision trees (`DAGMetric`)** in [`examples/04_jev_and_dag.py`](../examples/04_jev_and_dag.py) — see [`docs/02-judges-and-alternatives.md`](02-judges-and-alternatives.md).
- **`@observe` agent tracing + `dataset.evals_iterator()`** (`StepEfficiencyMetric`, `PlanAdherenceMetric`) and **pairwise `ArenaGEval`** in [`examples/05_observed_and_arena.py`](../examples/05_observed_and_arena.py) — see [`docs/04-tracing-and-rag-fidelity.md`](04-tracing-and-rag-fidelity.md).
- **Standalone Python 3.14 async execution** (without `nest_asyncio`), `tqdm` progress bars, and durable JSON/Markdown `RunReport` output — see [`docs/03-async-and-python-314.md`](03-async-and-python-314.md).
