"""Tool definitions exposed to the LangGraph wellness coach."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool


def build_coach_tools(retriever: Any) -> list[Any]:
    """Create the tool list bound to the provided Qdrant retriever."""

    @tool
    def search_wellness_knowledge(query: str) -> str:
        """Search the wellness knowledge base (exercise, sleep, nutrition, mental health)."""
        results = retriever.invoke(query)
        return (
            "\n\n".join(f"[Source {i}]:\n{d.page_content}" for i, d in enumerate(results, 1))
            or "No results."
        )

    @tool
    def hydration_calculator(weight_kg: float, activity_minutes: int = 0) -> str:
        """Estimate a daily water target from body weight and activity."""
        ounces = (35 * weight_kg + (activity_minutes / 30) * 350) / 29.5735
        return f"About {ounces:.0f} oz (~{ounces / 8:.1f} glasses); baseline is 8 glasses / 64 oz."

    return [search_wellness_knowledge, hydration_calculator]
