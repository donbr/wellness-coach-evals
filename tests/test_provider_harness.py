"""Offline verification of profile isolation, real transport counting and adapters."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys

os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_EVAL_MODE"] = "llm"
os.environ["DEEPEVAL_RETRY_MAX_ATTEMPTS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import pytest

from eval_lib.harness_config import (
    ModelProfile, RuntimeSettings, ROOT, load_models, load_runtime,
)
from eval_lib.harness_runtime import HarnessStopped, ProviderRuntime, RequestBudget

pytestmark = [pytest.mark.unit]


def runtime(tmp_path, handler, monkeypatch, **overrides):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-key")
    settings = RuntimeSettings.model_validate({**load_runtime().model_dump(),
        "min_interval_seconds": 0, **overrides})
    budget = RequestBudget(tmp_path / "requests.jsonl", load_models(), settings)
    rt = ProviderRuntime(load_models(), settings, budget, storage_root=tmp_path / "qdrant",
                         sync_transport_factory=lambda: httpx.MockTransport(handler),
                         async_transport_factory=lambda: httpx.MockTransport(handler))
    return rt, budget


def chat_response(content, **extra):
    return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 0,
        "model": "nvidia/nemotron-3.5-lightning:free", "choices": [{"index": 0,
        "message": {"role": "assistant", "content": content, **extra}, "finish_reason": "stop", "logprobs": None}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5, "cost": 0}})


@pytest.mark.parametrize("change", [
    {"model": "paid-model"}, {"base_url": "https://api.openai.com/v1"},
    {"base_url": "https://secret@example.com/v1"},
    {"generation": {"models": ["paid-model"]}}, {"generation": {"api_key": "not-a-config-field"}},
])
def test_free_profile_rejects_routing_and_secret_overrides(change):
    profile = load_models().model_dump()
    profile["roles"]["judge"].update(change)
    with pytest.raises(ValueError):
        ModelProfile.model_validate(profile)


@pytest.mark.parametrize("name, pattern", [
    ("anthropic", "future harness adapter"),
    ("gemini", "Select an explicit model"),
])
def test_future_native_profiles_do_not_dispatch(name, pattern):
    profile = load_models(ROOT / f"config/models/{name}.template.json")
    with pytest.raises(ValueError, match=pattern):
        profile.require("judge")


@pytest.mark.gemini
def test_gemini_native_vertex_judge_uses_counted_transport(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "offline-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    profile = load_models(ROOT / "config/models/gemini-gcp.json")
    settings = RuntimeSettings.model_validate({**load_runtime().model_dump(), "min_interval_seconds": 0})
    budget = RequestBudget(tmp_path / "requests.jsonl", profile, settings)
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": '{"score": 9, "reason": "fixture"}'}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            "modelVersion": "gemini-4-neon",
            "responseId": "vertex-fixture",
        })

    # Stub ADC so offline tests never hit metadata server or local gcloud credentials.
    import google.auth
    from google.oauth2.credentials import Credentials
    monkeypatch.setattr(google.auth, "default", lambda *a, **kw: (Credentials(token="offline-token"), "offline-project"))

    rt = ProviderRuntime(profile, settings, budget, storage_root=tmp_path / "qdrant",
                         sync_transport_factory=lambda: httpx.MockTransport(handler),
                         async_transport_factory=lambda: httpx.MockTransport(handler))
    try:
        from deepeval.metrics.g_eval.schema import ReasonScore
        judge = rt.judge()
        result, _ = judge.generate("fixture", schema=ReasonScore)
        assert result.score == 9
        assert budget.count == 1
        assert seen[0].endswith("/models/gemini-4-neon:generateContent")
        events = [json.loads(line) for line in budget.path.read_text().splitlines()]
        resp = [e for e in events if e["event"] == "response"][0]
        assert resp["resolved_model"] == "gemini-4-neon"
        assert resp["raw_scores"] == [9]
        assert resp["finish_reasons"] == ["STOP"]
    finally:
        rt.close()


@pytest.mark.gemini
def test_gemini_native_coach_and_embeddings_use_counted_transport(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "offline-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    import google.auth
    from google.oauth2.credentials import Credentials
    monkeypatch.setattr(google.auth, "default", lambda *a, **kw: (Credentials(token="offline-token"), "offline-project"))

    profile = load_models(ROOT / "config/models/gemini-gcp.json")
    settings = RuntimeSettings.model_validate({**load_runtime().model_dump(), "min_interval_seconds": 0})
    budget = RequestBudget(tmp_path / "requests.jsonl", profile, settings)
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if ":embedContent" in str(request.url) or ":predict" in str(request.url):
            return httpx.Response(200, json={"predictions": [{"embeddings": {"values": [0.1, 0.2, 0.3]}}]})
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "Coach reply"}]}, "finishReason": "STOP"}],
            "modelVersion": "gemini-4-hydrogen",
        })

    rt = ProviderRuntime(profile, settings, budget, storage_root=tmp_path / "qdrant",
                         sync_transport_factory=lambda: httpx.MockTransport(handler),
                         async_transport_factory=lambda: httpx.MockTransport(handler))
    try:
        from coach.agent import to_text
        assert to_text(rt.chat().invoke("hi").content) == "Coach reply"
        assert rt.embeddings().embed_query("hi") == [0.1, 0.2, 0.3]
        assert budget.count == 2
        assert seen[0].endswith("/models/gemini-4-hydrogen:generateContent")
        assert seen[1].endswith("/models/gemini-embedding-2:embedContent")
        events = [json.loads(line) for line in budget.path.read_text().splitlines() if json.loads(line)["event"] == "response"]
        assert events[1]["vector_dimensions"] == [3]
    finally:
        rt.close()


@pytest.mark.gemini
def test_vendor_agnostic_env_judge_and_storage_isolation(tmp_path, monkeypatch):
    from coach.knowledge_base import _storage_target
    from eval_lib.env import ensure_api_key
    from eval_lib.judge import CoachJudge, build_judge

    # Default embedder keeps base dir; non-default embedder isolates to avoid vector dim collisions.
    base_dir, base_col = _storage_target(tmp_path, "text-embedding-3-small")
    alt_dir, alt_col = _storage_target(tmp_path, "google_genai:gemini-embedding-2")
    assert base_dir == tmp_path and alt_dir != tmp_path and alt_col != base_col

    # Provider-aware ensure_api_key validates Vertex AI without requiring OPENAI_API_KEY.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "offline-project")
    ensure_api_key("google_genai:gemini-4-neon")

    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_CLOUD_PROJECT"):
        ensure_api_key("google_genai:gemini-4-neon")

    # build_judge routes google_genai: to DeepEval GeminiModel and bare names to CoachJudge.
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "offline-project")
    from deepeval.models import GeminiModel
    g_judge = build_judge("google_genai:gemini-4-neon")
    assert isinstance(g_judge, GeminiModel)
    assert hasattr(g_judge, "aclose")

    monkeypatch.setenv("OPENAI_API_KEY", "offline-openai-key")
    assert isinstance(build_judge("gpt-5-mini"), CoachJudge)


@pytest.mark.openrouter
def test_env_first_openrouter_deepeval_fallback_and_profile_env(monkeypatch):
    from coach.agent import build_chat_llm
    from coach.knowledge_base import build_embeddings
    from eval_lib.env import ensure_api_key
    from eval_lib.harness_config import default_models_path
    from eval_lib.judge import build_judge, resolve_judge_model

    # OpenRouter routing works directly from .env specs across chat, embeddings, and judge.
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-or-key")
    ensure_api_key("openrouter:nvidia/nemotron-3.5-lightning:free")
    chat = build_chat_llm("openrouter:nvidia/nemotron-3.5-lightning:free")
    emb = build_embeddings("openrouter:nvidia/nemotron-3.5-embed-1b:free")
    assert chat.model_name == "nvidia/nemotron-3.5-lightning:free"
    assert emb.model == "nvidia/nemotron-3.5-embed-1b:free"
    from deepeval.models import OpenRouterModel
    assert isinstance(build_judge("openrouter:nvidia/nemotron-3.5-lightning:free"), OpenRouterModel)

    # DeepEval native env flags resolve when JUDGE_MODEL is unset.
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.setenv("USE_GEMINI_MODEL", "YES")
    monkeypatch.setenv("GEMINI_MODEL_NAME", "gemini-4-neon")
    assert resolve_judge_model() == "google_genai:gemini-4-neon"

    # EVAL_MODELS_PROFILE overrides DEFAULT_MODELS for scripts/provider_examples.py.
    monkeypatch.setenv("EVAL_MODELS_PROFILE", "config/models/gemini-gcp.json")
    assert default_models_path() == ROOT / "config/models/gemini-gcp.json"


def test_requests_count_across_roles_and_examples(tmp_path, monkeypatch):
    seen = []
    def handler(request):
        seen.append(request)
        return chat_response("ok")
    rt, budget = runtime(tmp_path, handler, monkeypatch, max_requests=3, max_requests_per_example=2)
    try:
        with budget.context(example="01"):
            for role in ("judge", "coach"):
                rt.sync_sdk(role).chat.completions.create(model=rt.profile.roles[role].model,
                    messages=[{"role": "user", "content": "fixture"}])
            with pytest.raises(HarnessStopped, match="Per-example"):
                rt.sync_sdk("coach").chat.completions.create(model=rt.profile.roles["coach"].model,
                    messages=[{"role": "user", "content": "fixture"}])
        with budget.context(example="02"):
            rt.sync_sdk("judge").chat.completions.create(model=rt.profile.roles["judge"].model,
                messages=[{"role": "user", "content": "fixture"}])
            with pytest.raises(HarnessStopped, match="Shared"):
                rt.sync_sdk("judge").chat.completions.create(model=rt.profile.roles["judge"].model,
                    messages=[{"role": "user", "content": "fixture"}])
        assert budget.count == len(seen) == 3
        assert budget.example_counts == {"01": 2, "02": 1}
    finally:
        rt.close()


def test_terminal_status_blocks_other_role(tmp_path, monkeypatch):
    rt, budget = runtime(tmp_path, lambda _: httpx.Response(429, json={"error": {
        "metadata": {"limit_source": "fixture-limit", "provider_code": "fixture"}}}), monkeypatch)
    try:
        with pytest.raises(HarnessStopped):
            rt.sync_sdk("judge").chat.completions.create(model=rt.profile.roles["judge"].model,
                messages=[{"role": "user", "content": "fixture"}])
        with pytest.raises(HarnessStopped):
            rt.sync_sdk("coach").chat.completions.create(model=rt.profile.roles["coach"].model,
                messages=[{"role": "user", "content": "fixture"}])
        assert budget.count == 1
        response = [json.loads(l) for l in budget.path.read_text().splitlines() if json.loads(l)["event"] == "response"][0]
        assert response["limit_source"] == "fixture-limit"
    finally:
        rt.close()


@pytest.mark.parametrize("async_mode", [False, True])
def test_native_judge_uses_configured_runtime_and_counted_clients(tmp_path, monkeypatch, async_mode):
    bodies = []
    def handler(request):
        bodies.append(json.loads(request.content))
        return chat_response('{"score": 8, "reason": "fixture"}')
    rt, budget = runtime(tmp_path, handler, monkeypatch, max_output_tokens=777)
    try:
        from deepeval.metrics import GEval
        from deepeval.test_case import LLMTestCase, SingleTurnParams
        judge = rt.judge()
        metric = GEval(name="fixture", model=judge, evaluation_steps=["Score 0 to 10"],
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT], async_mode=async_mode)
        case = LLMTestCase(input="fixture", actual_output="fixture")
        score = asyncio.run(metric.a_measure(case, _show_indicator=False)) if async_mode else metric.measure(case, _show_indicator=False)
        assert score == .8
        assert budget.count == 1
        assert bodies[0]["max_tokens"] == 777
    finally:
        rt.close()


def test_embeddings_send_raw_strings_and_use_separate_store(tmp_path, monkeypatch):
    requests = []
    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert all(isinstance(text, str) for text in body["input"])
        return httpx.Response(200, json={"object": "list", "model": body["model"],
            "data": [{"index": i, "object": "embedding", "embedding": [1., 0., 0.]} for i, _ in enumerate(body["input"])],
            "usage": {"prompt_tokens": 2, "total_tokens": 2}})
    rt, budget = runtime(tmp_path, handler, monkeypatch, max_requests=6)
    try:
        retriever, contexts, client = rt.build_knowledge_base()
        assert contexts
        assert retriever.invoke("fixture")
        assert 3 <= budget.count <= 6
        assert {b["model"] for b in requests} == {rt.profile.roles["embedding"].model}
        assert (tmp_path / "qdrant").exists()
        client.close()
    finally:
        rt.close()


def test_bound_coach_uses_tools_through_counted_transport(tmp_path, monkeypatch):
    count = 0
    def handler(request):
        nonlocal count
        count += 1
        body = json.loads(request.content)
        assert body["tools"]
        if count == 1:
            return chat_response(None, tool_calls=[{"id": "search-1", "type": "function", "function": {
                "name": "search_wellness_knowledge", "arguments": '{"query": "fixture"}'}}])
        return chat_response("Answer from fixture")
    rt, budget = runtime(tmp_path, handler, monkeypatch)
    try:
        class Retriever:
            def invoke(self, query):
                from langchain_core.documents import Document
                return [Document(page_content="Retrieved fixture")]
        trace = rt.build_coach(Retriever())("fixture")
        assert trace.answer == "Answer from fixture"
        assert trace.calls[0]["tool"] == "search_wellness_knowledge"
        assert trace.retrieved_contexts == ["Retrieved fixture"]
        assert budget.count == 2
    finally:
        rt.close()


def test_example_wrapper_plan_needs_no_credentials(monkeypatch, tmp_path, capsys):
    from scripts.provider_examples import main
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    output = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["provider_examples.py", "--examples", "01", "04", "--output", str(output)])
    main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["examples"] == ["01", "04"]
    assert not plan["live"] and not output.exists()


@pytest.mark.parametrize("example, options, expected_requests, status, mode, cap", [
    ("01", ["--skip-llm"], 0, "returned", "sync", 12),
    ("04", [], 9, "returned", "sync", 12),
    ("04", [], 1, "partial", "sync", 1),
    ("04", [], 1, "partial", "async", 1),
])
def test_original_entrypoint_equivalent_executes_with_explicit_dependencies(
        example, options, expected_requests, status, mode, cap, monkeypatch, tmp_path):
    from scripts.provider_examples import main
    import eval_lib.harness_runtime as module
    original_runtime = module.ProviderRuntime
    settings_path = tmp_path / "runtime.json"
    settings_path.write_text(json.dumps({**load_runtime().model_dump(),
        "max_requests": cap, "max_requests_per_example": cap, "min_interval_seconds": 0, "execution": mode}))
    def handler(request):
        return chat_response('{"verdict": true, "score": 10, "reason": "mock branching result"}')
    def make_runtime(profile, settings, budget, *, storage_root):
        return original_runtime(profile, settings, budget, storage_root=storage_root,
            sync_transport_factory=lambda: httpx.MockTransport(handler),
            async_transport_factory=lambda: httpx.MockTransport(handler))
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-key")
    monkeypatch.setattr(module, "ProviderRuntime", make_runtime)
    output = tmp_path / "output"
    argv = ["provider_examples.py", "--examples", example, "--runtime", str(settings_path),
            "--output", str(output), "--live", "--", *options]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["results"][0]["status"] == status
    assert summary["dispatched"] == expected_requests
    if mode == "async":
        from deepeval.utils import get_or_create_event_loop
        assert not asyncio.all_tasks(get_or_create_event_loop())
