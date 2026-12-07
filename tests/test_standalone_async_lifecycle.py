"""Offline validation of the staged standalone suite, across every judge-using stage."""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_async_lifecycle import Judge, Metric

# Opt in when validating the related course repository alongside this project.
STANDALONE_SCRIPT = os.environ.get("STANDALONE_EVAL_SCRIPT")
pytestmark = [
    pytest.mark.unit,
    pytest.mark.lifecycle,
    pytest.mark.skipif(
        not STANDALONE_SCRIPT, reason="Set STANDALONE_EVAL_SCRIPT to validate the standalone suite"
    ),
]


@pytest.mark.parametrize('sync', [False, True])
@pytest.mark.parametrize('failure', [None, 'rag', 'retention', 'case', 'trajectory'])
def test_standalone(monkeypatch, tmp_path, capsys, sync, failure):
    spec = importlib.util.spec_from_file_location('standalone_under_test', STANDALONE_SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    j = Judge()
    client = SimpleNamespace(closed=False)
    client.close = lambda: setattr(client, 'closed', True)
    monkeypatch.setattr(m, 'ensure_api_key', lambda: None)
    monkeypatch.setattr(m, 'CoachJudge', lambda: j)
    retriever = SimpleNamespace(invoke=lambda _: [SimpleNamespace(page_content='context')])
    monkeypatch.setattr(m, 'build_knowledge_base', lambda: (retriever, ['context' * 60], client))
    monkeypatch.setattr(m, 'build_coach_trace', lambda _: lambda q: SimpleNamespace(
        answer='answer', retrieved_contexts=['context'],
        calls=[{'tool': 'search_wellness_knowledge', 'arguments': {}}]))

    def factory(*args, **kw):
        fail = None
        if failure == 'rag' and kw.get('penalize_ambiguous_claims'):
            fail = 2
        if failure == 'case' and kw.get('name') == 'Escalation':
            fail = 2
        return Metric(kw.get('model', j), kw.get('async_mode', not sync), fail_on=fail)

    for name in ('GEval', 'AnswerRelevancyMetric', 'FaithfulnessMetric', 'ContextualPrecisionMetric',
                 'ContextualRecallMetric', 'ContextualRelevancyMetric', 'ToolCorrectnessMetric',
                 'ArgumentCorrectnessMetric'):
        monkeypatch.setattr(m, name, factory)
    monkeypatch.setattr(m, 'TaskCompletionMetric', lambda **kw:
                        Metric(j, kw['async_mode'], fail_on=1 if failure == 'trajectory' else None))
    monkeypatch.setattr(m, 'KnowledgeRetentionMetric', lambda **kw:
                        Metric(j, kw['async_mode'], fail_on=2 if failure == 'retention' else None))

    def evaluate(**kw):
        assert kw['async_config'].run_async is False
        for tc in kw['test_cases']:
            for metric in kw['metrics']:
                metric.measure(tc)
    monkeypatch.setattr(m, 'evaluate', evaluate)

    class Synthesizer:
        def __init__(self, **kw):
            self.metric = Metric(j, kw['async_mode'])
        def generate_goldens_from_contexts(self, **kw):
            self.metric.measure(None)
            return []
        async def a_generate_goldens_from_contexts(self, **kw):
            await self.metric.a_measure(None)
            return []
    monkeypatch.setattr(m, 'Synthesizer', Synthesizer)
    target = tmp_path / 'standalone'
    args = argparse.Namespace(tasks=[1, 2, 3, 4, 6, 7, 8, 9], sync=sync,
                              max_concurrent=2, no_report=False, output=target)
    if failure in {'rag', 'retention', 'case'}:
        with pytest.raises((RuntimeError, ExceptionGroup)):
            asyncio.run(m._run(args))
    else:
        asyncio.run(m._run(args))
    report = json.loads(target.with_suffix('.json').read_text())
    assert report['metadata']['status'] == ('partial/aborted' if failure else 'completed')
    assert ('Saved PARTIAL report' in capsys.readouterr().out) is bool(failure)
    assert j.closed and client.closed
    assert m._ACTIVE_REPORT is None
    assert j.sync_calls > 0  # Framework evaluate uses only the sync transport.
    assert (j.async_calls > 0) is (not sync)
