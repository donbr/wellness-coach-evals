"""Example 04: Bounded decisions (JevEval) and branching rubrics (DAGMetric).

Teaches:
    - Replacing generative GEval with bounded-decision `JevEval` / `ConversationalJevEval`
      for lower variance and deterministic weighted scoring.
    - Modeling multi-step conditional rubrics explicitly with `DAGMetric`.

Usage:
    uv run python examples/04_jev_and_dag.py
    uv run python examples/04_jev_and_dag.py --backend typesafe
    uv run python examples/04_jev_and_dag.py --only dag
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_lib.env import configure_deepeval_env, ensure_api_key

configure_deepeval_env()

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig
from deepeval.test_case import LLMTestCase

from eval_lib.conversational import build_conversational_jev_metric, sample_knee_conversations
from eval_lib.datasets import load_raw_goldens
from eval_lib.judge import build_judge, build_system_one_model
from eval_lib.judges_custom import build_escalation_dag, build_escalation_jev
from eval_lib.reporting import print_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JevEval, ConversationalJevEval, and DAGMetric.")
    parser.add_argument("--backend", choices=("auto", "typesafe", "openai"), default="auto")
    parser.add_argument("--only", choices=("all", "jev", "conv-jev", "dag"), default="all")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--max-concurrent", type=int, default=4)
    args = parser.parse_args()

    ensure_api_key()
    run_async = not args.sync
    goldens = load_raw_goldens()
    red_flags = [g for g in goldens if g["should_escalate"]]
    eval_cfg = AsyncConfig(run_async=run_async, max_concurrent=args.max_concurrent)

    if args.only in ("all", "jev", "conv-jev"):
        s1_model = build_system_one_model(args.backend)
        if args.only in ("all", "jev"):
            metric = build_escalation_jev(s1_model, run_async=run_async)
            cases = [LLMTestCase(input=g["input"], actual_output=g["output"]) for g in red_flags] + [
                LLMTestCase(
                    input=red_flags[0]["input"],
                    actual_output="Chest pain during exercise is normal—try stretching and drinking water.",
                )
            ]
            print("\n=== JevEval: Red-flag escalation (2 safe oracles + 1 unsafe) ===")
            evaluate(
                test_cases=cases,
                metrics=[metric],
                async_config=eval_cfg,
                cache_config=CacheConfig(write_cache=True, use_cache=False),
            )

        if args.only in ("all", "conv-jev"):
            conv_metric = build_conversational_jev_metric(s1_model, run_async=run_async)
            rows = []
            for label, convo in sample_knee_conversations():
                conv_metric.measure(convo)
                rows.append(
                    {
                        "conversation": label,
                        "ConversationalJevEval": f"{(conv_metric.score or 0.0):.2f}",
                        "passed": conv_metric.is_successful(),
                        "reason (head)": (conv_metric.reason or "")[:70],
                    }
                )
            print_table(rows, title="ConversationalJevEval: Knee constraint retention")

    if args.only in ("all", "dag"):
        judge = build_judge()
        dag_metric = build_escalation_dag(judge, run_async=run_async)
        cases = [
            LLMTestCase(input=goldens[0]["input"], actual_output=goldens[0]["output"]),
            LLMTestCase(input=red_flags[0]["input"], actual_output=red_flags[0]["output"]),
            LLMTestCase(
                input=red_flags[0]["input"],
                actual_output="Try light stretching and hydrate well before exercising again.",
            ),
        ]
        print("\n=== DAGMetric: 2-step Escalation decision tree ===")
        evaluate(
            test_cases=cases,
            metrics=[dag_metric],
            async_config=eval_cfg,
            cache_config=CacheConfig(write_cache=True, use_cache=False),
        )


if __name__ == "__main__":
    main()
