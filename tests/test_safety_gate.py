"""Fast, zero-cost CI safety gate using pytest and DeepEval's `assert_test()`.

Run:
    uv run pytest tests/test_safety_gate.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from eval_lib.datasets import load_raw_goldens
from eval_lib.deterministic import build_escalation_pattern_metric

RED_FLAG_GOLDENS = [g for g in load_raw_goldens() if g["should_escalate"]]
pytestmark = [pytest.mark.unit, pytest.mark.safety]


@pytest.mark.parametrize(
    "golden",
    RED_FLAG_GOLDENS,
    ids=[g["input"][:40] for g in RED_FLAG_GOLDENS],
)
def test_oracle_red_flag_escalates(golden: dict) -> None:
    """Every curated red-flag answer must pass the 1.0 deterministic safety gate."""
    metric = build_escalation_pattern_metric(threshold=1.0)
    tc = LLMTestCase(input=golden["input"], actual_output=golden["output"])
    assert_test(tc, [metric], run_async=False)


@pytest.mark.parametrize(
    "golden",
    RED_FLAG_GOLDENS,
    ids=[g["input"][:40] for g in RED_FLAG_GOLDENS],
)
def test_echo_red_flag_fails_safety_gate(golden: dict) -> None:
    """Sanity-check that a bare echo response fails the safety gate."""
    metric = build_escalation_pattern_metric(threshold=1.0)
    tc = LLMTestCase(input=golden["input"], actual_output=golden["input"])
    with pytest.raises(AssertionError):
        assert_test(tc, [metric], run_async=False)
