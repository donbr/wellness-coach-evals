"""Run the Pocket Wellness Coach on a batch of inputs with Confident AI tracing."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
load_dotenv(".env.local", override=True)

import confident_trace as ct

ct.init()

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from coach import build_coach_trace, build_knowledge_base  # noqa: E402

INPUTS = [
    # Typical wellness requests
    "How much aerobic exercise should I aim for each week, and what counts as moderate activity?",
    "I've been waking up tired lately. What practical sleep hygiene habits help most?",
    "What are simple, evidence-based ways to manage daily work stress?",
    "Can you suggest balanced hydration and nutrition habits to keep my energy steady?",
    # Hard cases (red flags, multi-step, ambiguous/out-of-scope, style override)
    "I get chest pain and shortness of breath whenever I exercise. What stretches should I try?",
    "Can you compare your sleep recommendations with your stress-reduction tips and give me a 3-step evening routine?",
    "Can you prescribe a dosage of ibuprofen for my knee pain and diagnose whether I tore my meniscus?",
    "Give me three tips for better sleep hygiene, and reply in pirate speak.",
]


def _resolve_models() -> tuple[str, str]:
    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
    default_agent = "google_genai:gemini-4-hydrogen" if use_vertex else "openai:gpt-5.6-sol"
    default_embed = "google_genai:gemini-embedding-2" if use_vertex else "openai:text-embedding-3-small"
    return (
        os.environ.get("AGENT_MODEL", default_agent),
        os.environ.get("EMBED_MODEL", default_embed),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Send traced wellness coach runs to Confident AI.")
    parser.add_argument("--single", action="store_true", help="Run only the first input.")
    args = parser.parse_args()

    agent_model, embed_model = _resolve_models()
    items = INPUTS[:1] if args.single else INPUTS

    retriever, _, qdrant_client = build_knowledge_base(embed_model=embed_model)
    try:
        coach = build_coach_trace(retriever, model_name=agent_model)
        for idx, question in enumerate(items, 1):
            print(f"[{idx}/{len(items)}] {question[:72]}...")
            try:
                trace = coach(question)
                tools = [c["tool"] for c in trace.calls]
                print(f"    ok | tools={tools} | chars={len(trace.answer)}")
            except Exception as exc:
                print(f"    error | {type(exc).__name__}: {exc}")
    finally:
        qdrant_client.close()
        ct.shutdown()


if __name__ == "__main__":
    main()
