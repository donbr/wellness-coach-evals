"""Example 02: RAG faithfulness (default vs. strict) and agent trajectory metrics.

Teaches:
    - Why default FaithfulnessMetric passes uncontradicted inventions while
      `penalize_ambiguous_claims=True` catches them.
    - Why ToolCorrectnessMetric catches a guesser that skipped the knowledge base.

Usage:
    uv run python examples/02_rag_and_trajectory.py
    uv run python examples/02_rag_and_trajectory.py --sync
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_lib.env import configure_deepeval_env, ensure_api_key

configure_deepeval_env()

from deepeval.test_case import LLMTestCase, ToolCall
from tqdm import tqdm

from coach import build_coach_trace, build_knowledge_base
from eval_lib.agent_metrics import build_trajectory_metrics
from eval_lib.datasets import load_raw_goldens
from eval_lib.judge import build_judge
from eval_lib.rag_metrics import build_rag_metrics
from eval_lib.reporting import print_table


async def _score_rag_async(
    tc: LLMTestCase,
    metrics: dict[str, Any],
    semaphore: asyncio.Semaphore,
    progress: tqdm,
) -> dict[str, str]:
    async def _one(name: str, metric: Any) -> tuple[str, str]:
        async with semaphore:
            await metric.a_measure(tc)
            progress.set_postfix_str(name)
            progress.update(1)
            return name, f"{(metric.score or 0.0):.2f}"

    async with asyncio.TaskGroup() as tasks:
        pending = [tasks.create_task(_one(name, metric)) for name, metric in metrics.items()]
    return dict(task.result() for task in pending)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG and agent trajectory evaluations.")
    parser.add_argument("--sync", action="store_true", help="Force sequential execution.")
    parser.add_argument("--max-concurrent", type=int, default=4)
    args = parser.parse_args()
    if args.max_concurrent < 1:
        parser.error("--max-concurrent must be at least 1")

    asyncio.run(_run(args))


async def _run(args: argparse.Namespace) -> None:
    """Keep every async judge call and client cleanup on this run's loop."""
    ensure_api_key()
    run_async = not args.sync
    judge = build_judge()
    goldens = load_raw_goldens()

    qdrant_client = None
    try:
        retriever, _, qdrant_client = build_knowledge_base()
        # --- Part A: RAG metrics (default vs. strict faithfulness) ---
        question = goldens[0]["input"]
        context = [d.page_content for d in retriever.invoke(question)]
        expected = goldens[0]["output"]
        answers = [
            ("grounded", "For lower-back pain, try Cat-Cow, Bird Dog and Knee-to-Chest stretches, done slowly."),
            ("one detail wrong", "For lower-back pain, try Cat-Cow and Bird Dog, holding each for a full 10 minutes."),
            ("invented", "For lower-back pain, hang upside down for 20 minutes daily to decompress the spine."),
        ]
        rag_metrics = build_rag_metrics(judge, run_async=run_async)

        rag_rows = []
        with tqdm(total=len(answers) * len(rag_metrics), desc="RAG metrics", unit="metric") as bar:
            for label, answer in answers:
                tc = LLMTestCase(
                    input=question,
                    actual_output=answer,
                    expected_output=expected,
                    retrieval_context=context,
                )
                row = {"answer": label}
                if run_async:
                    sem = asyncio.Semaphore(args.max_concurrent)
                    row.update(await _score_rag_async(tc, rag_metrics, sem, bar))
                else:
                    for name, metric in rag_metrics.items():
                        bar.set_postfix_str(f"{label} | {name}")
                        metric.measure(tc)
                        row[name] = f"{(metric.score or 0.0):.2f}"
                        bar.update(1)
                rag_rows.append(row)
        print_table(rag_rows, title=f"RAG metrics: '{question}'")

        # --- Part B: Agent trajectory (coach with tools vs. guesser) ---
        coach_trace = build_coach_trace(retriever)
        coach_result = coach_trace(question)
        expected_tools = [ToolCall(name="search_wellness_knowledge")]
        levels = build_trajectory_metrics(judge, run_async=run_async)

        traj_rows = []
        for who, reply, calls in (
            ("coach (tools)", coach_result.answer, coach_result.calls),
            ("guesser (no tools)", answers[0][1], []),
        ):
            row = {"agent": who, "tools called": " -> ".join(c["tool"] for c in calls) or "(none)"}
            tc = LLMTestCase(
                input=question,
                actual_output=reply,
                tools_called=[ToolCall(name=c["tool"], input_parameters=c["arguments"]) for c in calls],
                expected_tools=expected_tools,
            )
            for name, metric in levels:
                if name == "ArgumentCorrectness" and not calls:
                    row[name] = "- (no calls)"
                    continue
                try:
                    if run_async:
                        await metric.a_measure(tc)
                    else:
                        metric.measure(tc)
                    row[name] = f"{float(metric.score):.2f}"
                except Exception as exc:
                    row[name] = f"ERROR ({type(exc).__name__}: {exc})"
            traj_rows.append(row)
        print_table(traj_rows, title="Agent trajectory metrics (coach vs. guesser)")
    finally:
        try:
            if qdrant_client is not None:
                qdrant_client.close()
        finally:
            await judge.aclose()


if __name__ == "__main__":
    main()
