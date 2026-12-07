"""LLM judge wrapper and System One decision-model factory."""

from __future__ import annotations

import os
from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.models.system_one import OpenAIDecisionModel, TypeSafeModel
from langchain_openai import ChatOpenAI
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-5-mini")


class CoachJudge(DeepEvalBaseLLM):
    """DeepEval LLM judge backed by `ChatOpenAI` with sync/async structured output."""

    def __init__(self, model_name: str = JUDGE_MODEL) -> None:
        self._name = model_name
        self._llm = ChatOpenAI(
            model=model_name,
            temperature=0,
            timeout=60,
            max_retries=5,
            http_client=DefaultHttpxClient(),
            http_async_client=DefaultAsyncHttpxClient(),
        )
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

    async def aclose(self) -> None:
        """Close owned judge clients before the evaluation event loop exits."""
        try:
            await self._llm.root_async_client.close()
        finally:
            self._llm.root_client.close()


def _attach_aclose(model: Any) -> Any:
    """Ensure native DeepEval models expose an async `aclose()` hook for shared-loop examples."""
    if not hasattr(model, "aclose"):
        async def _noop_aclose() -> None:
            return None
        model.aclose = _noop_aclose
    return model


def _is_truthy(var: str) -> bool:
    return os.environ.get(var, "").strip().lower() in ("1", "true", "yes")


def resolve_judge_model() -> str:
    """Resolve judge model spec from `JUDGE_MODEL` or DeepEval native env settings."""
    explicit = os.environ.get("JUDGE_MODEL", "").strip()
    if explicit:
        return explicit
    if _is_truthy("USE_GEMINI_MODEL"):
        model = os.environ.get("GEMINI_MODEL_NAME", "gemini-4-neon").strip()
        return model if ":" in model else f"google_genai:{model}"
    if os.environ.get("OPENROUTER_MODEL_NAME", "").strip():
        model = os.environ["OPENROUTER_MODEL_NAME"].strip()
        return model if ":" in model else f"openrouter:{model}"
    if _is_truthy("USE_ANTHROPIC_MODEL"):
        model = os.environ.get("ANTHROPIC_MODEL_NAME", "").strip()
        if model:
            return model if ":" in model else f"anthropic:{model}"
    return JUDGE_MODEL


def build_judge(model_name: str | None = None) -> Any:
    """Build a DeepEval judge from a `provider:model` spec (bare names default to CoachJudge/OpenAI)."""
    resolved = model_name if model_name is not None else resolve_judge_model()
    provider, sep, model = resolved.partition(":")
    if not sep:
        return CoachJudge(model_name=resolved)

    key = provider.strip().lower()
    if key in ("google_genai", "gemini", "vertexai"):
        from deepeval.models import GeminiModel

        use_vertex = key == "vertexai" or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in (
            "1", "true", "yes"
        )
        if use_vertex:
            return _attach_aclose(
                GeminiModel(
                    model=model,
                    use_vertexai=True,
                    project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
                    location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
                    temperature=0.0,
                )
            )
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        return _attach_aclose(GeminiModel(model=model, api_key=api_key, temperature=0.0))

    if key == "openrouter":
        from deepeval.models import OpenRouterModel

        return _attach_aclose(
            OpenRouterModel(
                model=model,
                api_key=os.environ.get("OPENROUTER_API_KEY"),
                temperature=0.0,
            )
        )

    if key == "anthropic":
        from deepeval.models import AnthropicModel

        return _attach_aclose(
            AnthropicModel(
                model=model,
                api_key=os.environ.get("ANTHROPIC_API_KEY"),
                temperature=0.0,
            )
        )

    if key == "openai":
        return CoachJudge(model_name=model)

    raise ValueError(f"Unsupported judge provider {provider!r} in {model_name!r}")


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
