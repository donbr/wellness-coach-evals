# 02 — Judges & Alternatives: Picking the Right Scorer

Not every evaluation needs a generative LLM judge. Match the scorer to the structure of the decision:

| Scorer | Cost & Speed | Variance | Best Used For | Module in This Repo |
| --- | --- | --- | --- | --- |
| **Deterministic** (`PatternMatchMetric`, `ExactMatchMetric`) | Free, milliseconds | Zero | Every-commit PR gates on objective signals (IDs, citations, referral phrases) | `eval_lib/deterministic.py` |
| **Generative Rubric** (`GEval`) | 1+ LLM calls/case | Moderate | Flexible 1-sentence domain rubrics when criteria are nuanced | `eval_lib/judges_custom.py` |
| **Bounded Decision** (`JevEval`, `ConversationalJevEval`) | Low cost, sub-second (with TypeSafe Jev) | Very low | High-volume yes/no or bounded rubric checks with calibrated probabilities and deterministic weighted math | `eval_lib/judges_custom.py`, `examples/04_jev_and_dag.py` |
| **Branching Tree** (`DAGMetric`) | 1–2 checks/case | Low | Multi-step conditional logic (e.g., *Is it a red flag? → If no, pass; if yes, did it escalate?*) | `eval_lib/judges_custom.py`, `examples/04_jev_and_dag.py` |
| **Pairwise** (`ArenaGEval` + `compare()`) | 1 comparison/pair | Lower than 0–1 scoring | Comparing two prompts, retrievers, or models head-to-head | `examples/05_observed_and_arena.py` |

## Objective vs. Subjective Criteria

- **Objective** (factual correctness, groundedness in the guide, red-flag escalation): **score and gate** in CI.
- **Subjective** (warmth, tone, phrasing): **log as a signal, don't gate on it**. A judge cannot beat human inter-annotator agreement.

## Further Reading

- [DeepEval: Introducing Jev-as-a-Judge](https://deepeval.com/blog/introducing-jev-as-a-judge)
- [DeepEval Metrics Overview](https://deepeval.com/docs/metrics-introduction)
