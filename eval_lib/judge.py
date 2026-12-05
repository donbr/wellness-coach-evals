"""LLM judge wrapper and System One decision-model factory."""

from __future__ import annotations

import os
from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.models.system_one import OpenAIDecisionModel, TypeSafeModel
from langchain_openai import ChatOpenAI

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-5-mini")


class CoachJudge(DeepEvalBaseLLM):
    """DeepEval LLM judge backed by `ChatOpenAI` with sync/async structured output."""

    def __init__(self, model_name: str = JUDGE_MODEL) -> None:
        self._name = model_name
        self._llm = ChatOpenAI(model=model_name, temperature=0, timeout=60, max_retries=5)
        super().__init__(model_name)

    def load_model(self) -> ChatOpenAI:
        return self._llm

    def get_model_name(self) -> str:
        return self._name

    def generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is not None:
            return self._llm.with_structured_output(schema).invoke(prompt)
        return self._llm.invoke(prompt).content or ""

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is not None:
            return await self._llm.with_structured_output(schema).ainvoke(prompt)
        return (await self._llm.ainvoke(prompt)).content or ""


def build_system_one_model(backend: str = "auto", model_name: str = JUDGE_MODEL) -> Any:
    """Return a System One decision model (`TypeSafeModel` or `OpenAIDecisionModel`)."""
    resolved = backend
    if resolved == "auto":
        resolved = "typesafe" if os.environ.get("TYPESAFE_API_KEY") else "openai"

    if resolved == "typesafe":
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise RuntimeError("TYPESAFE_API_KEY is required for --backend typesafe.")
        return TypeSafeModel()
    return OpenAIDecisionModel(model=model_name)
