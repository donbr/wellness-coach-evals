"""Provider-independent, credential-free configuration for evaluation harnesses.

Model/adapter selection, operational controls, and test scenarios live in
different files. Loading a plan never loads dotenv or constructs an SDK client.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ROOT / "config/models/openrouter-free.json"
DEFAULT_PROBE_RUNTIME = ROOT / "config/runtime/probe.json"
DEFAULT_EXAMPLE_RUNTIME = ROOT / "config/runtime/examples.json"
DEFAULT_SCENARIOS = ROOT / "config/scenarios/examples.json"
IMPLEMENTED_ADAPTERS = {"openai_compatible", "gemini_native"}


class RoleModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    adapter: Literal["openai_compatible", "anthropic_native", "gemini_native"]
    provider: str
    model: str | None
    base_url: str
    api_key_env: str | None = None
    generation: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_endpoint(self):
        url = urlsplit(self.base_url)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("base_url must be HTTPS without credentials, query or fragment")
        if self.adapter == "openai_compatible" and not self.api_key_env:
            raise ValueError("api_key_env is required for openai_compatible roles")
        if self.api_key_env is not None and (not self.api_key_env.isidentifier() or self.api_key_env.upper() != self.api_key_env):
            raise ValueError("api_key_env must name an uppercase environment variable, not contain a key")
        # These settings belong to the transport/runtime, never a model payload.
        reserved = {"model", "models", "plugins", "tools", "messages", "input", "stream", "api_key",
                    "base_url", "max_tokens", "max_completion_tokens", "temperature", "response_format",
                    "logprobs", "top_logprobs"}
        if reserved.intersection(self.generation):
            raise ValueError("generation contains a reserved routing/runtime/schema option")
        return self


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    free_only: bool
    roles: dict[Literal["judge", "coach", "embedding"], RoleModel]

    @model_validator(mode="after")
    def validate_free_models(self):
        if not self.roles:
            raise ValueError("profile must define at least one role")
        if self.free_only:
            for role in self.roles.values():
                if (role.provider != "openrouter" or urlsplit(role.base_url).hostname != "openrouter.ai"
                        or role.adapter != "openai_compatible" or not role.model
                        or not role.model.endswith(":free") or role.model.strip() != role.model):
                    raise ValueError("free_only requires explicit OpenRouter :free model IDs")
        return self

    def require(self, role: str) -> RoleModel:
        if role not in self.roles:
            raise ValueError(f"Profile {self.name!r} has no {role} role")
        config = self.roles[role]
        if config.adapter not in IMPLEMENTED_ADAPTERS:
            raise ValueError(f"{config.adapter} is a future harness adapter; DeepEval support is separate")
        if not config.model:
            raise ValueError(f"Select an explicit model for role {role!r} before live use")
        return config


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timeout_seconds: float = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0)
    max_requests: int = Field(gt=0, le=10000)
    max_requests_per_example: int | None = Field(default=None, gt=0, le=10000)
    min_interval_seconds: float = Field(ge=0)
    sdk_retries: Literal[0] = 0
    deepeval_attempts: Literal[1] = 1
    execution: Literal["sync", "async"] = "sync"

    @model_validator(mode="after")
    def finite_controls(self):
        if not all(math.isfinite(v) for v in (self.timeout_seconds, self.temperature, self.min_interval_seconds)):
            raise ValueError("runtime controls must be finite")
        return self


def default_models_path() -> Path:
    """Return `EVAL_MODELS_PROFILE` if set in env, otherwise `DEFAULT_MODELS`."""
    override = os.environ.get("EVAL_MODELS_PROFILE", "").strip()
    if not override:
        return DEFAULT_MODELS
    candidate = Path(override)
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_models(path: Path | None = None) -> ModelProfile:
    target = path if path is not None else default_models_path()
    return ModelProfile.model_validate_json(Path(target).read_text())


def load_runtime(path: Path = DEFAULT_PROBE_RUNTIME) -> RuntimeSettings:
    return RuntimeSettings.model_validate_json(Path(path).read_text())


def load_scenarios(path: Path = DEFAULT_SCENARIOS) -> dict:
    return json.loads(Path(path).read_text())
