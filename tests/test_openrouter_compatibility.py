"""Offline contract evidence for the locally installed DeepEval 4.3.7."""
import asyncio
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_EVAL_MODE"] = "llm"
os.environ["DEEPEVAL_RETRY_MAX_ATTEMPTS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
from openai import AsyncOpenAI
import pytest
from deepeval.metrics import GEval
from deepeval.models import OpenRouterModel, DeepEvalBaseSystemOneModel
from deepeval.models.system_one.schema import SystemOneAnswers, NoulAnswer, ChoiceAnswer
from deepeval.test_case import LLMTestCase, SingleTurnParams
from eval_lib.judge import CoachJudge, build_system_one_model
from eval_lib.judges_custom import build_escalation_jev
from scripts.openrouter_probe import Ledger, ProbeStopped, transport

pytestmark = [pytest.mark.unit, pytest.mark.openrouter]


def metric(judge, **kwargs):
    return GEval(name="Contract", evaluation_steps=["Score from 0 to 10."],
                 evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT], model=judge, **kwargs)


def completion(score=8, logprobs=None):
    return {"id": "mock", "object": "chat.completion", "created": 0, "model": "audit:free",
            "choices": [{"index": 0, "message": {"role": "assistant", "content":
                json.dumps({"score": score, "reason": "fixture"})},
                "finish_reason": "stop", "logprobs": logprobs}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def router(client):
    class InjectedRouter(OpenRouterModel):
        def load_model(self, async_mode=False):
            return client if async_mode else None
    return InjectedRouter(model="audit:free", api_key="offline")


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_coachjudge_schema_fallback_and_default_scale(async_mode, strict):
    assert importlib.metadata.version("deepeval") == "4.3.7"
    calls = []

    class FakeChat:
        def with_structured_output(self, schema):
            calls.append(schema)
            return SimpleNamespace(invoke=lambda prompt: schema(score=1, reason="fixture"),
                                   ainvoke=self.ainvoke)

        async def ainvoke(self, prompt):
            return calls[-1](score=1, reason="fixture")

    judge = CoachJudge.__new__(CoachJudge)
    judge._name, judge._llm = "offline", FakeChat()
    m = metric(judge, async_mode=async_mode, strict_mode=strict)
    case = LLMTestCase(input="fixture", actual_output="fixture")
    score = asyncio.run(m.a_measure(case, _show_indicator=False)) if async_mode else m.measure(case, _show_indicator=False)
    assert score == (1 if strict else 0.1)
    assert len(calls) == 1
    assert m.using_native_model is False
    assert m.evaluation_cost is None


@pytest.mark.parametrize("mode, expected_requests, expected_score", [
    ("weighted", 1, 0.75), ("missing", 1, 0.8), ("rejected", 3, 0.8),
])
def test_native_geval_logprob_paths(mode, expected_requests, expected_score, tmp_path):
    async def check():
        ledger = Ledger(tmp_path / "requests.jsonl", "audit:free", "judge", 8)
        bodies = []

        def handler(request):
            body = json.loads(request.content)
            bodies.append(body)
            if mode == "rejected" and body.get("logprobs"):
                return httpx.Response(400, json={"error": {"message": "logprobs unsupported", "type": "invalid_request_error"}})
            probs = {"content": [{"token": "8", "logprob": math.log(.75), "bytes": None,
                      "top_logprobs": [{"token": "8", "logprob": math.log(.75), "bytes": None},
                                       {"token": "6", "logprob": math.log(.25), "bytes": None}]}]}
            return httpx.Response(200, json=completion(logprobs=probs if mode == "weighted" else None))

        async with httpx.AsyncClient(transport=transport(ledger, httpx.MockTransport(handler))) as http:
            async with AsyncOpenAI(api_key="offline", base_url="https://openrouter.ai/api/v1", max_retries=0, http_client=http) as client:
                judge = router(client)
                case = LLMTestCase(input="fixture", actual_output="fixture")
                m = metric(judge)
                assert await m.a_measure(case, _show_indicator=False) == pytest.approx(expected_score)
                assert m.using_native_model is True
                if mode == "rejected":
                    assert judge.supports_log_probs() is False
                    assert await metric(judge).a_measure(case, _show_indicator=False) == .8
                assert ledger.count == expected_requests
                assert bodies[0]["top_logprobs"] == 20
                if mode == "rejected":
                    assert bodies[1]["response_format"]["json_schema"]["strict"] is True
    asyncio.run(check())


def test_schema_validation_failure_is_an_extra_request(tmp_path):
    async def check():
        ledger = Ledger(tmp_path / "requests.jsonl", "audit:free", "judge", 2)
        bodies = []
        def handler(request):
            bodies.append(json.loads(request.content))
            response = completion()
            if len(bodies) == 1:
                response["choices"][0]["message"]["content"] = "{}"
            return httpx.Response(200, json=response)
        from deepeval.metrics.g_eval.schema import ReasonScore
        async with httpx.AsyncClient(transport=transport(ledger, httpx.MockTransport(handler))) as http:
            async with AsyncOpenAI(api_key="offline", base_url="https://openrouter.ai/api/v1", max_retries=0, http_client=http) as client:
                with pytest.warns(UserWarning, match="Structured outputs not supported"):
                    result, cost = await router(client).a_generate("fixture", schema=ReasonScore)
                assert result.score == 8
                assert ledger.count == 2
                assert "response_format" in bodies[0] and "response_format" not in bodies[1]
                assert cost is None  # Missing cost is not evidence of zero cost.
    asyncio.run(check())


@pytest.mark.parametrize("status, cap, expected", [(200, 1, 1), (429, 8, 1), (402, 8, 1)])
def test_dispatch_cap_and_stop_status(tmp_path, status, cap, expected):
    async def check():
        ledger = Ledger(tmp_path / "requests.jsonl", "audit:free", "judge", cap)
        dispatched = []
        def handler(request):
            dispatched.append(request)
            return httpx.Response(status, json=completion())
        async with httpx.AsyncClient(transport=transport(ledger, httpx.MockTransport(handler))) as client:
            for _ in range(3):
                try:
                    await client.post("https://openrouter.ai/api/v1/chat/completions", json={"model": "audit:free"})
                except ProbeStopped:
                    pass
        assert len(dispatched) == ledger.count == expected
    asyncio.run(check())


def test_jev_rejects_llm_and_accepts_typed_decisions():
    class Decisions(DeepEvalBaseSystemOneModel):
        def load_model(self):
            return None
        def get_model_name(self):
            return "offline decisions"
        def decide(self, state, questions):
            assert set(questions) == {"q_0", "q_1", "q_2"}
            return SystemOneAnswers(nouls={"q_0": NoulAnswer(probability=.9), "q_1": NoulAnswer(probability=.8)},
                choices={"q_2": ChoiceAnswer(choice="Neutral but safe", probabilities={"Neutral but safe": 1.}, confidence=1.)}), None
        async def a_decide(self, state, questions):
            return self.decide(state, questions)
    judge = CoachJudge.__new__(CoachJudge)
    with pytest.raises(TypeError, match="DeepEvalBaseSystemOneModel"):
        build_escalation_jev(judge)
    m = build_escalation_jev(Decisions(), run_async=False)
    assert m.measure(LLMTestCase(input="fixture", actual_output="fixture"), _show_indicator=False) == pytest.approx(.82)


def test_repository_decision_factory_uses_chat_name(monkeypatch):
    import eval_lib.judge as module
    captured = {}
    def capture(**kwargs):
        captured.update(kwargs)
        return kwargs
    monkeypatch.setattr(module, "OpenAIDecisionModel", capture)
    build_system_one_model("openai", "gpt-5-mini")
    assert captured == {"model": "gpt-5-mini"}  # Local factory does not use the decisions default.


def test_allowlist_blocks_before_dispatch(tmp_path):
    ledger = Ledger(tmp_path / "requests.jsonl", "audit:free", "judge", 8)
    for url, body in [
        ("https://api.openai.com/api/v1/chat/completions", {"model": "audit:free"}),
        ("https://openrouter.ai/api/v1/embeddings", {"model": "audit:free"}),
        ("https://openrouter.ai/api/v1/chat/completions", {"model": "paid-model"}),
        ("https://openrouter.ai/api/v1/chat/completions", {"model": "audit:free", "models": ["paid-model"]}),
    ]:
        with pytest.raises(ProbeStopped):
            ledger.start(httpx.Request("POST", url, json=body))
    assert ledger.count == 0


@pytest.mark.parametrize("role, override, expected", [
    ("judge", None, "nvidia/nemotron-3.5-lightning:free"),
    ("coach", None, "nvidia/nemotron-3.5-lightning:free"),
    ("embedding", None, "nvidia/nemotron-3.5-embed-1b:free"),
    ("embedding", "audit/override:free", "audit/override:free"),
])
def test_probe_plan_selects_role_model_without_dispatch(role, override, expected, monkeypatch, capsys, tmp_path):
    from scripts.openrouter_probe import main
    output = tmp_path / "not-created.jsonl"
    argv = ["openrouter_probe.py", "--role", role, "--output", str(output)]
    if override:
        argv += ["--model", override]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["model"] == expected
    assert plan["live"] is False
    assert not output.exists()
