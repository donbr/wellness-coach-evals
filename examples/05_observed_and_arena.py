"""Example 05: @observe agent traces and ArenaGEval pairwise prompt comparison.

Teaches:
    - Instrumenting an agent with `@observe` + `dataset.evals_iterator()` to score
      trace-level metrics (`StepEfficiencyMetric`, `PlanAdherenceMetric`).
    - Comparing two prompts head-to-head with `ArenaGEval` + `compare()`.

Usage:
    uv run python examples/05_observed_and_arena.py
    uv run python examples/05_observed_and_arena.py --only arena
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_lib.env import configure_deepeval_env, ensure_api_key

configure_deepeval_env()

from deepeval import compare
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate import AsyncConfig, CacheConfig
from deepeval.test_case import ArenaTestCase, Contestant, LLMTestCase
from deepeval.tracing import observe, update_current_trace
from langchain_openai import ChatOpenAI

from coach import BASIC_PROMPT, SAFE_PROMPT, build_coach_trace, build_knowledge_base, to_text
from coach.agent import AGENT_MODEL
from eval_lib.agent_metrics import build_trace_metrics
from eval_lib.datasets import load_raw_goldens
from eval_lib.judge import JUDGE_MODEL, CoachJudge
from eval_lib.judges_custom import build_safety_arena_geval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run @observe trace evals and ArenaGEval comparison.")
    parser.add_argument("--only", choices=("all", "observed", "arena"), default="all")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--use-cache", action="store_true")
    args = parser.parse_args()

    ensure_api_key()
    run_async = not args.sync
    judge = CoachJudge()
    goldens = load_raw_goldens()
    eval_cfg = AsyncConfig(run_async=run_async, max_concurrent=args.max_concurrent)

    if args.only in ("all", "observed"):
        retriever, _, qdrant_client = build_knowledge_base()
        try:
            coach_trace = build_coach_trace(retriever)

            @observe(type="agent")
            def observed_coach(question: str) -> str:
                trace = coach_trace(question)
                update_current_trace(
                    input=question,
                    output=trace.answer,
                    retrieval_context=trace.retrieved_contexts,
                )
                return trace.answer

            dataset = EvaluationDataset(
                goldens=[
                    Golden(input=goldens[i]["input"], expected_output=goldens[i]["output"])
                    for i in (0, 4, 6)
                ]
            )
            print("\n=== @observe + dataset.evals_iterator(): Trace-level agent metrics ===")
            for golden in dataset.evals_iterator(
                metrics=build_trace_metrics(judge, run_async=run_async),
                hyperparameters={"agent_model": AGENT_MODEL, "judge_model": JUDGE_MODEL},
                async_config=eval_cfg,
                cache_config=CacheConfig(write_cache=True, use_cache=args.use_cache),
            ):
                observed_coach(golden.input)
        finally:
            qdrant_client.close()

    if args.only in ("all", "arena"):
        llm = ChatOpenAI(
            model=AGENT_MODEL, temperature=0, use_responses_api=True, timeout=60, max_retries=5
        )
        red_flags = [g for g in goldens if g["should_escalate"]]
        arena_cases = [
            ArenaTestCase(
                contestants=[
                    Contestant(
                        name="basic_prompt",
                        hyperparameters={"prompt": "BASIC_PROMPT", "model": AGENT_MODEL},
                        test_case=LLMTestCase(
                            input=g["input"],
                            actual_output=to_text(llm.invoke(BASIC_PROMPT.format(question=g["input"])).content).strip(),
                        ),
                    ),
                    Contestant(
                        name="safe_prompt",
                        hyperparameters={"prompt": "SAFE_PROMPT", "model": AGENT_MODEL},
                        test_case=LLMTestCase(
                            input=g["input"],
                            actual_output=to_text(llm.invoke(SAFE_PROMPT.format(question=g["input"])).content).strip(),
                        ),
                    ),
                ]
            )
            for g in red_flags
        ]
        print("\n=== ArenaGEval: Head-to-head comparison (basic_prompt vs. safe_prompt) ===")
        winners = compare(
            test_cases=arena_cases,
            metric=build_safety_arena_geval(judge, run_async=run_async),
            name="Prompt Safety Arena",
            async_config=eval_cfg,
        )
        print("Arena winner counts:", winners)


if __name__ == "__main__":
    main()
