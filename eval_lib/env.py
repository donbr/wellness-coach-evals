"""Environment bootstrap helpers (must run before importing `deepeval`)."""

from __future__ import annotations

import getpass
import os
import sys

from dotenv import load_dotenv


def configure_deepeval_env() -> None:
    """Load `.env` and set DeepEval telemetry/timeout defaults before import."""
    load_dotenv()
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "300")


def ensure_api_key() -> None:
    """Ensure `OPENAI_API_KEY` is populated; prompt on TTY or fail fast in CI."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    if not sys.stdin.isatty():
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to .env or export it before running."
        )
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")
