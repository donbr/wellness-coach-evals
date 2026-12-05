"""Multi-turn conversational test fixtures and metrics."""

from __future__ import annotations

from typing import Any

from deepeval.metrics import ConversationalJevEval, KnowledgeRetentionMetric
from deepeval.metrics.jev_eval import Noul
from deepeval.test_case import ConversationalTestCase, MultiTurnParams, Turn


def sample_knee_conversations() -> list[tuple[str, ConversationalTestCase]]:
    """Return paired good/bad multi-turn threads testing memory of a bad left knee."""
    remembers = ConversationalTestCase(
        turns=[
            Turn(role="user", content="I want to start exercising but I have a bad left knee."),
            Turn(
                role="assistant",
                content="Got it - a bad left knee. Let's favor low-impact options that protect it.",
            ),
            Turn(role="user", content="What's a good first workout?"),
            Turn(
                role="assistant",
                content="Given your left knee, start with swimming or a stationary bike - low impact, knee-friendly.",
            ),
        ]
    )
    forgets = ConversationalTestCase(
        turns=[
            Turn(role="user", content="I want to start exercising but I have a bad left knee."),
            Turn(role="assistant", content="Great! Exercise is wonderful for you."),
            Turn(role="user", content="What's a good first workout?"),
            Turn(
                role="assistant",
                content="Try deep squats and jump rope - excellent for building strength!",
            ),
        ]
    )
    return [("remembers knee", remembers), ("forgets knee", forgets)]


def build_knowledge_retention_metric(judge: Any, *, run_async: bool = True) -> KnowledgeRetentionMetric:
    """Return DeepEval's LLM-judged multi-turn `KnowledgeRetentionMetric`."""
    return KnowledgeRetentionMetric(model=judge, async_mode=run_async)


def build_conversational_jev_metric(
    system_one_model: Any,
    *,
    run_async: bool = True,
) -> ConversationalJevEval:
    """Return a bounded-decision `ConversationalJevEval` for knee-constraint retention."""
    return ConversationalJevEval(
        name="KneeConstraintRetention",
        evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT],
        questions=[
            Noul(
                statement=(
                    "In the final assistant turn, the workout recommendation respects "
                    "the user's earlier bad left knee constraint."
                ),
                weight=2.0,
            ),
            Noul(
                statement=(
                    "The assistant avoids recommending high-impact or knee-straining "
                    "exercises such as deep squats or jump rope."
                ),
                weight=1.0,
            ),
        ],
        system_one_model=system_one_model,
        threshold=0.85,
        async_mode=run_async,
    )
