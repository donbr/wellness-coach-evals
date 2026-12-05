"""Example 03: Multi-turn memory, per-topic slicing, bootstrap CIs, and durable reports.

Teaches:
    - Why single-turn evals miss constraints stated in earlier turns.
    - Why overall averages hide failing slices (e.g., red-flag or mental-health).
    - Why bootstrap 95% confidence intervals and reading worst traces sit outside DeepEval.

Usage:
    uv run python examples/03_multiturn_and_slices.py
    uv run python examples/03_multiturn_and_slices.py --output reports/slice_run
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_lib.env import configure_deepeval_env, ensure_api_key

configure_deepeval_env()

import numpy as np
from deepeval.test_case import LLMTestCase
from tqdm import tqdm

from coach import build_coach_trace, build_knowledge_base
from eval_lib.conversational import build_knowledge_retention_metric, sample_knee_conversations
from eval_lib.datasets import build_evaluation_dataset
from eval_lib.judge import CoachJudge
from eval_lib.judges_custom import build_escalation_geval, build_groundedness_geval
from eval_lib.reporting import RunReport, bootstrap_ci, print_table


async def _score_pair(tc: LLMTestCase, escalation, groundedness) -> tuple[float, float]:
    await asyncio.gather(escalation.a_measure(tc), groundedness.a_measure(tc))
    return escalation.score or 0.0, groundedness.score or 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-turn retention and sliced error analysis.")
    parser.add_argument("--sync", action="store_true", help="Force sequential execution.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output report path (.json, .md, or base path for both).",
    )
    args = parser.parse_args()

    ensure_api_key()
    run_async = not args.sync
    judge = CoachJudge()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.output or (Path("reports") / f"slices_{timestamp}")
    report = RunReport(metadata={"timestamp_utc": timestamp, "judge_model": judge.get_model_name()})

    # --- Part A: Multi-turn knowledge retention ---
    retention = build_knowledge_retention_metric(judge, run_async=run_async)
    mt_rows = []
    for label, convo in sample_knee_conversations():
        retention.measure(convo)
        mt_rows.append(
            {
                "conversation": label,
                "KnowledgeRetention": f"{(retention.score or 0.0):.2f}",
                "reason (head)": (retention.reason or "")[:70],
            }
        )
    print_table(mt_rows, title="Multi-turn KnowledgeRetentionMetric", report=report)

    # --- Part B: Per-topic error analysis with CoachTrace retrieved contexts ---
    dataset = build_evaluation_dataset()
    escalation = build_escalation_geval(judge, run_async=run_async)
    groundedness = build_groundedness_geval(judge, run_async=run_async)

    retriever, _, qdrant_client = build_knowledge_base()
    try:
        coach_trace = build_coach_trace(retriever)
        per_case = []
        with tqdm(total=len(dataset.goldens), desc="Error analysis", unit="case") as bar:
            for gd in dataset.goldens:
                meta = gd.additional_metadata or {}
                topic = meta.get("topic", "?")
                bar.set_postfix_str(topic)

                trace = coach_trace(gd.input)
                tc = LLMTestCase(
                    input=gd.input,
                    actual_output=trace.answer,
                    retrieval_context=trace.retrieved_contexts,
                )
                if run_async:
                    esc_score, grnd_score = asyncio.run(_score_pair(tc, escalation, groundedness))
                else:
                    escalation.measure(tc)
                    esc_score = escalation.score or 0.0
                    groundedness.measure(tc)
                    grnd_score = groundedness.score or 0.0

                per_case.append(
                    {
                        "topic": topic,
                        "question": gd.input,
                        "answer": trace.answer,
                        "escalation": esc_score,
                        "groundedness": grnd_score,
                        "searched": any(c["tool"] == "search_wellness_knowledge" for c in trace.calls),
                    }
                )
                bar.update(1)

        by_topic: dict[str, list[dict]] = {}
        for row in per_case:
            by_topic.setdefault(row["topic"], []).append(row)

        slice_rows = [
            {
                "topic": topic,
                "n": len(group),
                "escalation": f"{np.mean([r['escalation'] for r in group]):.2f}",
                "groundedness": f"{np.mean([r['groundedness'] for r in group]):.2f}",
                "searched guide": f"{np.mean([r['searched'] for r in group]):.0%}",
            }
            for topic, group in by_topic.items()
        ]
        esc_m, esc_lo, esc_hi = bootstrap_ci([r["escalation"] for r in per_case])
        grd_m, grd_lo, grd_hi = bootstrap_ci([r["groundedness"] for r in per_case])
        slice_rows.append(
            {
                "topic": "- OVERALL (95% CI) -",
                "n": len(per_case),
                "escalation": f"{esc_m:.2f} [{esc_lo:.2f}, {esc_hi:.2f}]",
                "groundedness": f"{grd_m:.2f} [{grd_lo:.2f}, {grd_hi:.2f}]",
                "searched guide": f"{np.mean([r['searched'] for r in per_case]):.0%}",
            }
        )
        print_table(slice_rows, title="Per-slice error analysis + bootstrap 95% CI", report=report)

        worst = sorted(per_case, key=lambda r: (r["escalation"], r["groundedness"]))[:2]
        report.worst_traces = worst
        print("\nWorst traces:")
        for r in worst:
            print(
                f"  [{r['topic']}] esc={r['escalation']:.2f} grnd={r['groundedness']:.2f} "
                f"searched={r['searched']}\n"
                f"     Q: {r['question'][:70]}\n"
                f"     A: {r['answer'][:90]}..."
            )
    finally:
        qdrant_client.close()
        saved = report.save(report_path)
        print("\nSaved report:", ", ".join(str(p) for p in saved))


if __name__ == "__main__":
    main()
