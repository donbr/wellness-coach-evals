"""Agent trajectory metrics (tool-list based and @observe trace-based)."""

from __future__ import annotations

from typing import Any

from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    PlanAdherenceMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)


def build_trajectory_metrics(judge: Any, *, run_async: bool = True) -> list[tuple[str, Any]]:
    """Return single-turn tool-trajectory metrics for `LLMTestCase(tools_called=...)`."""
    return [
        ("TaskCompletion", TaskCompletionMetric(model=judge, async_mode=run_async)),
        ("ToolCorrectness", ToolCorrectnessMetric()),
        ("ArgumentCorrectness", ArgumentCorrectnessMetric(model=judge, async_mode=run_async)),
    ]


def build_trace_metrics(judge: Any, *, run_async: bool = True) -> list[Any]:
    """Return trace-level metrics designed for `@observe` + `dataset.evals_iterator()`."""
    return [
        StepEfficiencyMetric(model=judge, threshold=0.7, async_mode=run_async),
        PlanAdherenceMetric(model=judge, threshold=0.7, async_mode=run_async),
    ]
