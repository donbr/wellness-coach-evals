"""Ground-truth dataset loading (`data/goldens.json`) and offline synthesis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.synthesizer import Synthesizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLDENS_PATH = REPO_ROOT / "data" / "goldens.json"


def load_raw_goldens(path: Path = DEFAULT_GOLDENS_PATH) -> list[dict[str, Any]]:
    """Load versioned golden records from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def build_evaluation_dataset(path: Path = DEFAULT_GOLDENS_PATH) -> EvaluationDataset:
    """Convert `data/goldens.json` into a DeepEval `EvaluationDataset` with slice metadata."""
    raw = load_raw_goldens(path)
    return EvaluationDataset(
        goldens=[
            Golden(
                input=g["input"],
                expected_output=g["output"],
                additional_metadata={
                    "topic": g["topic"],
                    "should_escalate": g["should_escalate"],
                    "must_include": g["must_include"],
                },
            )
            for g in raw
        ]
    )


def synthesize_candidate_goldens(
    guide_contexts: list[str],
    judge: Any,
    *,
    max_chunks: int = 4,
    run_async: bool = True,
    max_concurrent: int = 2,
) -> list[Golden]:
    """Generate candidate synthetic goldens from approved guide chunks (for offline review)."""
    sample_chunks = [c for c in guide_contexts if len(c) > 320][:max_chunks]
    synthesizer = Synthesizer(
        model=judge,
        async_mode=run_async,
        max_concurrent=max_concurrent,
    )
    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=[[chunk] for chunk in sample_chunks],
        include_expected_output=True,
        max_goldens_per_context=1,
    )
    for gd in goldens:
        gd.additional_metadata = {
            "topic": "synthetic",
            "should_escalate": False,
            "must_include": [],
        }
    return goldens
