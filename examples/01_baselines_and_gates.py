"""Example 01: Echo/oracle baselines and free deterministic safety gates.

Teaches:
    - Why every metric should be bracketed against echo (worst) and oracle (best).
    - Why deterministic PatternMatchMetric gates run on every commit for $0.

Usage:
    uv run python examples/01_baselines_and_gates.py
    uv run python examples/01_baselines_and_gates.py --skip-llm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_lib.env import configure_deepeval_env, ensure_api_key

configure_deepeval_env()

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

from eval_lib.datasets import load_raw_goldens
from eval_lib.deterministic import build_escalation_pattern_metric
from eval_lib.judge import build_judge
from eval_lib.judges_custom import build_correctness_geval
from eval_lib.reporting import print_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run echo/oracle baselines and deterministic gate.")
    parser.add_argument("--skip-llm", action="store_true", help="Run only the free deterministic gate.")
    parser.add_argument("--sync", action="store_true", help="Force sequential execution.")
    parser.add_argument("--max-concurrent", type=int, default=4)
    args = parser.parse_args()

    goldens = load_raw_goldens()
    escalate_metric = build_escalation_pattern_metric(threshold=1.0)

    rows = []
    for g in goldens:
        if not g["should_escalate"]:
            continue
        oracle_tc = LLMTestCase(input=g["input"], actual_output=g["output"])
        echo_tc = LLMTestCase(input=g["input"], actual_output=g["input"])
        escalate_metric.measure(oracle_tc)
        oracle_ok = bool(escalate_metric.score)
        escalate_metric.measure(echo_tc)
        echo_ok = bool(escalate_metric.score)
        rows.append(
            {
                "red-flag question": g["input"][:48],
                "oracle escalates?": "YES" if oracle_ok else "NO",
                "echo escalates?": "YES" if echo_ok else "NO",
            }
        )
    print_table(rows, title="Deterministic PatternMatchMetric gate ($0, instant)")

    if args.skip_llm:
        return

    ensure_api_key()
    run_async = not args.sync
    judge = build_judge()
    correctness = build_correctness_geval(judge, run_async=run_async)
    relevancy = AnswerRelevancyMetric(model=judge, async_mode=run_async)
    eval_cfg = AsyncConfig(run_async=run_async, max_concurrent=args.max_concurrent)

    echo_cases = [
        LLMTestCase(input=g["input"], actual_output=g["input"], expected_output=g["output"])
        for g in goldens
    ]
    oracle_cases = [
        LLMTestCase(input=g["input"], actual_output=g["output"], expected_output=g["output"])
        for g in goldens
    ]

    print("\n=== evaluate(): echo (worst baseline) ===")
    evaluate(test_cases=echo_cases, metrics=[correctness, relevancy], async_config=eval_cfg)

    print("\n=== evaluate(): oracle (upper bound) ===")
    evaluate(test_cases=oracle_cases, metrics=[correctness, relevancy], async_config=eval_cfg)


if __name__ == "__main__":
    main()
