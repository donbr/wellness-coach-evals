"""Offline regression coverage for shared judge loops and interrupted reports."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = [pytest.mark.unit, pytest.mark.lifecycle]


def load_example(filename):
    spec = importlib.util.spec_from_file_location("example_under_test", ROOT / "examples" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Judge:
    def __init__(self):
        self.loop = None
        self.closed = False
        self.async_calls = 0
        self.sync_calls = 0

    def get_model_name(self):
        return "offline"

    def check_loop(self):
        loop = asyncio.get_running_loop()
        if self.loop is None:
            self.loop = loop
        assert self.loop is loop, "shared judge crossed event loops"
        assert not self.closed

    async def aclose(self):
        self.check_loop()
        self.closed = True


class Metric:
    def __init__(self, judge, run_async, fail_on=None):
        self.judge = judge
        self.run_async = run_async
        self.fail_on = fail_on
        self.calls = 0
        self.score = 1.0
        self.reason = "offline"

    def _measure(self):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("injected evaluation failure")

    async def a_measure(self, tc):
        assert self.run_async
        self.judge.check_loop()
        self.judge.async_calls += 1
        await asyncio.sleep(0)
        self._measure()

    def measure(self, tc):
        assert not self.run_async, "async metric invoked through sync wrapper"
        self.judge.sync_calls += 1
        self._measure()


def setup_run(monkeypatch, module):
    judge = Judge()
    client = SimpleNamespace(closed=False)
    client.close = lambda: setattr(client, "closed", True)
    monkeypatch.setattr(module, "ensure_api_key", lambda: None)
    monkeypatch.setattr(module, "build_judge", lambda: judge)
    retriever = SimpleNamespace(invoke=lambda _: [SimpleNamespace(page_content="context")])
    monkeypatch.setattr(module, "build_knowledge_base", lambda: (retriever, [], client))
    monkeypatch.setattr(module, "build_coach_trace", lambda _: lambda q: SimpleNamespace(
        answer="answer", retrieved_contexts=["context"],
        calls=[{"tool": "search_wellness_knowledge", "arguments": {}}],
    ))
    return judge, client


@pytest.mark.parametrize("sync", [False, True])
def test_rag_and_trajectory_share_loop(monkeypatch, sync):
    module = load_example("02_rag_and_trajectory.py")
    judge, client = setup_run(monkeypatch, module)
    monkeypatch.setattr(module, "load_raw_goldens", lambda: [{"input": "q", "output": "a"}])
    monkeypatch.setattr(module, "build_rag_metrics", lambda j, run_async: {
        name: Metric(j, run_async) for name in ("faithfulness", "relevance")
    })
    monkeypatch.setattr(module, "build_trajectory_metrics", lambda j, run_async: [
        ("TaskCompletion", Metric(j, run_async)),
        ("ArgumentCorrectness", Metric(j, run_async)),
    ])
    asyncio.run(module._run(argparse.Namespace(sync=sync, max_concurrent=2)))
    assert judge.closed and client.closed
    assert (judge.sync_calls if sync else judge.async_calls) == 9
    assert (judge.async_calls if sync else judge.sync_calls) == 0


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("failure", [None, "retention", "case", "knowledge_base", "cleanup"])
def test_slices_report_completion_and_cleanup(monkeypatch, tmp_path, capsys, sync, failure):
    module = load_example("03_multiturn_and_slices.py")
    judge, client = setup_run(monkeypatch, module)
    monkeypatch.setattr(module, "sample_knee_conversations", lambda: [("a", object()), ("b", object())])
    monkeypatch.setattr(module, "build_knowledge_retention_metric", lambda j, run_async:
                        Metric(j, run_async, fail_on=2 if failure == "retention" else None))
    monkeypatch.setattr(module, "build_evaluation_dataset", lambda: SimpleNamespace(goldens=[
        SimpleNamespace(input="q", additional_metadata={"topic": "exercise"}) for _ in range(3)
    ]))
    monkeypatch.setattr(module, "build_escalation_geval", lambda j, run_async:
                        Metric(j, run_async, fail_on=2 if failure == "case" else None))
    monkeypatch.setattr(module, "build_groundedness_geval", lambda j, run_async: Metric(j, run_async))
    if failure == "knowledge_base":
        def fail_kb():
            raise RuntimeError("injected KB failure")
        monkeypatch.setattr(module, "build_knowledge_base", fail_kb)
    if failure == "cleanup":
        def fail_close():
            client.closed = True
            raise RuntimeError("injected cleanup failure")
        client.close = fail_close
    target = tmp_path / "run"
    if failure:
        with pytest.raises((RuntimeError, ExceptionGroup)):
            asyncio.run(module._run(argparse.Namespace(sync=sync, output=target)))
    else:
        asyncio.run(module._run(argparse.Namespace(sync=sync, output=target)))
    report = json.loads(target.with_suffix(".json").read_text())
    status = "partial/aborted" if failure else "completed"
    assert report["metadata"]["status"] == status
    assert status in target.with_suffix(".md").read_text()
    assert ("Saved PARTIAL report" in capsys.readouterr().out) is bool(failure)
    assert judge.closed
    assert client.closed is (failure not in {"retention", "knowledge_base"})
    if failure == "case":
        completed_cases = next(t["rows"] for t in report["tables"] if t["title"] == "Completed case results")
        assert len(completed_cases) == 1


def test_parallel_failure_cancels_sibling_before_cleanup():
    module = load_example("03_multiturn_and_slices.py")
    cancelled = []

    async def fail(_):
        await asyncio.sleep(0)
        raise RuntimeError("failure")

    async def pending(_):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    async def run():
        with pytest.raises(ExceptionGroup):
            await module._score_pair(None, SimpleNamespace(a_measure=fail), SimpleNamespace(a_measure=pending))
        assert cancelled == [True]

    asyncio.run(run())


def test_judges_own_transports_and_close_them(monkeypatch):
    from eval_lib.judge import CoachJudge

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")

    async def run():
        first = CoachJudge()
        second = CoachJudge()
        first_llm, second_llm = first.load_model(), second.load_model()
        assert first_llm.http_client is not second_llm.http_client
        assert first_llm.http_async_client is not second_llm.http_async_client
        try:
            await first.aclose()
            assert first_llm.http_client.is_closed
            assert first_llm.http_async_client.is_closed
            assert not second_llm.http_client.is_closed
            assert not second_llm.http_async_client.is_closed
        finally:
            await second.aclose()

    asyncio.run(run())
