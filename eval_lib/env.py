"""Environment bootstrap helpers (must run before importing `deepeval`)."""

from __future__ import annotations

import getpass
import os
import sys

from dotenv import load_dotenv


_TRACING_INITIALIZED = False


def configure_deepeval_env() -> None:
    """Load `.env` and `.env.local`, set DeepEval defaults, and init Confident tracing."""
    global _TRACING_INITIALIZED
    load_dotenv()
    load_dotenv(".env.local", override=True)
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "300")
    os.environ.setdefault("DEEPEVAL_RESULTS_FOLDER", "reports/raw")
    allow_tracing = (
        not os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("CONFIDENT_TRACE_IN_PYTEST", "").strip() == "1"
    )
    if not _TRACING_INITIALIZED and allow_tracing and os.environ.get("CONFIDENT_API_KEY"):
        import confident_trace as ct

        ct.init()
        _TRACING_INITIALIZED = True


def _provider_for(model_spec: str) -> str:
    provider, sep, _ = model_spec.partition(":")
    return provider.strip().lower() if sep else "openai"


def _is_truthy(var: str) -> bool:
    return os.environ.get(var, "").strip().lower() in ("1", "true", "yes")


def ensure_api_key(*model_specs: str) -> None:
    """Validate credentials for configured provider(s); prompt on TTY for OpenAI."""
    specs = [s for s in model_specs if s] or [
        os.environ.get(var, "")
        for var in ("AGENT_MODEL", "JUDGE_MODEL", "EMBED_MODEL")
        if os.environ.get(var)
    ]
    if not specs:
        if _is_truthy("USE_GEMINI_MODEL"):
            specs = ["google_genai:gemini"]
        elif _is_truthy("USE_ANTHROPIC_MODEL"):
            specs = ["anthropic:claude"]
        elif os.environ.get("OPENROUTER_MODEL_NAME"):
            specs = ["openrouter:model"]
    providers = {_provider_for(s) for s in specs} or {"openai"}

    for provider in sorted(providers):
        if provider in ("google_genai", "gemini", "vertexai"):
            use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in (
                "1", "true", "yes"
            )
            if use_vertex or provider == "vertexai":
                if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
                    raise RuntimeError(
                        "GOOGLE_CLOUD_PROJECT is required when using Vertex AI. "
                        "Add it to .env or export it before running."
                    )
            elif not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
                raise RuntimeError(
                    "Set GOOGLE_API_KEY/GEMINI_API_KEY or enable GOOGLE_GENAI_USE_VERTEXAI=true "
                    "with GOOGLE_CLOUD_PROJECT in .env."
                )
        elif provider == "openrouter":
            if not os.environ.get("OPENROUTER_API_KEY"):
                raise RuntimeError(
                    "OPENROUTER_API_KEY is not set. Add it to .env or export it before running."
                )
        elif provider == "anthropic":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Add it to .env or export it before running."
                )
        elif provider == "openai":
            if os.environ.get("OPENAI_API_KEY"):
                continue
            if not sys.stdin.isatty():
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Add it to .env or export it before running."
                )
            os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")
