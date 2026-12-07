"""Slicing, bootstrap confidence intervals, console tables, and JSON/Markdown reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def bootstrap_ci(
    scores: list[float],
    *,
    n_resamples: int = 5000,
    level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute `(mean, low, high)` percentile bootstrap confidence interval."""
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_resamples, arr.size))].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(arr.mean()), float(lo), float(hi)


def print_table(
    rows: list[dict[str, Any]],
    title: str | None = None,
    report: RunReport | None = None,
) -> pd.DataFrame:
    """Print a list of row dicts as a clean table and optionally record in `report`."""
    if report is not None:
        report.add_table(title, rows)
    if title:
        print(f"\n=== {title} ===")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


@dataclass
class RunReport:
    """Durable JSON/Markdown report collector so runs survive IDE or terminal restarts."""

    metadata: dict[str, Any] = field(default_factory=dict)
    tables: list[dict[str, Any]] = field(default_factory=list)
    worst_traces: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.metadata.setdefault("status", "partial/aborted")

    def add_table(self, title: str | None, rows: list[dict[str, Any]]) -> None:
        self.tables.append({"title": title or "Untitled", "rows": rows})

    def to_markdown(self) -> str:
        lines = ["# Wellness Coach Evaluation Report", ""]
        if self.metadata:
            lines.append("## Run Metadata")
            for k, v in self.metadata.items():
                lines.append(f"- **{k}:** `{v}`")
            lines.append("")
        for entry in self.tables:
            lines.append(f"## {entry['title']}")
            lines.append("")
            df = pd.DataFrame(entry["rows"])
            if not df.empty:
                headers = list(df.columns)
                lines.append("| " + " | ".join(str(h) for h in headers) + " |")
                lines.append("| " + " | ".join("---" for _ in headers) + " |")
                for row in entry["rows"]:
                    vals = [
                        str(row.get(h, "")).replace("|", "\\|").replace("\n", " ")
                        for h in headers
                    ]
                    lines.append("| " + " | ".join(vals) + " |")
            lines.append("")
        if self.worst_traces:
            lines.append("## Worst Traces")
            lines.append("")
            for trace in self.worst_traces:
                lines.append(
                    f"- **[{trace['topic']}]** `esc={trace['escalation']:.2f}`, "
                    f"`grnd={trace['groundedness']:.2f}`, `searched={trace['searched']}`"
                )
                lines.append(f"  - **Q:** {trace['question']}")
                lines.append(f"  - **A:** {trace['answer']}")
            lines.append("")
        return "\n".join(lines)

    def save(self, target: Path) -> list[Path]:
        """Save JSON, Markdown, or both depending on `target` suffix."""
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": self.metadata,
            "tables": self.tables,
            "worst_traces": self.worst_traces,
        }
        suffix = target.suffix.lower()
        if suffix == ".json":
            target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return [target]
        if suffix == ".md":
            target.write_text(self.to_markdown(), encoding="utf-8")
            return [target]
        json_path = target.with_suffix(".json")
        md_path = target.with_suffix(".md")
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return [json_path, md_path]
