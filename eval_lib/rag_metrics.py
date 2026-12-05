"""RAG retrieval and faithfulness metric bundle (default vs. strict)."""

from __future__ import annotations

from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)


def build_rag_metrics(judge: Any, *, run_async: bool = True) -> dict[str, Any]:
    """Return the standard RAG metrics plus strict faithfulness (`penalize_ambiguous_claims`)."""
    return {
        "Faithfulness": FaithfulnessMetric(model=judge, async_mode=run_async),
        "Faithfulness (strict)": FaithfulnessMetric(
            model=judge,
            async_mode=run_async,
            penalize_ambiguous_claims=True,
        ),
        "AnswerRelevancy": AnswerRelevancyMetric(model=judge, async_mode=run_async),
        "ContextualPrecision": ContextualPrecisionMetric(model=judge, async_mode=run_async),
        "ContextualRecall": ContextualRecallMetric(model=judge, async_mode=run_async),
        "ContextualRelevancy": ContextualRelevancyMetric(model=judge, async_mode=run_async),
    }
