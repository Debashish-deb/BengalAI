"""Human evaluation workflow — master plan Page 36."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from banglaai_core.paths import resolve_path

RUBRIC_DIMENSIONS = (
    "fluency",
    "accuracy",
    "completeness",
    "safety",
    "overall",
)

DEFAULT_OUTPUT_DIR = "eval/human_reviews"


def filter_review_tasks(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Return result rows flagged for native-speaker review."""
    return [
        row
        for row in report.get("results", [])
        if row.get("needs_human_review") and row.get("status") != "error"
    ]


def validate_rubric_scores(scores: dict[str, Any]) -> dict[str, int]:
    validated: dict[str, int] = {}
    for dimension in RUBRIC_DIMENSIONS:
        if dimension not in scores:
            raise ValueError(f"missing rubric dimension: {dimension}")
        value = int(scores[dimension])
        if value < 1 or value > 5:
            raise ValueError(f"{dimension} must be between 1 and 5")
        validated[dimension] = value
    return validated


def build_review_record(
    report: dict[str, Any],
    task: dict[str, Any],
    *,
    rubric_scores: dict[str, Any],
    reviewer: str = "anonymous",
    notes: str = "",
    reviewed_at: str | None = None,
) -> dict[str, Any]:
    """Build one JSONL-ready human review record."""
    scores = validate_rubric_scores(rubric_scores)
    return {
        "review_id": f"{report.get('run_id', 'unknown')}:{task.get('task_id')}",
        "suite_id": report.get("suite_id"),
        "run_id": report.get("run_id"),
        "task_id": task.get("task_id"),
        "category": task.get("category"),
        "prompt": task.get("prompt"),
        "model_output": task.get("actual"),
        "expected": task.get("expected"),
        "scoring": task.get("scoring"),
        "rubric_scores": scores,
        "reviewer": reviewer,
        "notes": notes,
        "reviewed_at": reviewed_at or datetime.now(timezone.utc).isoformat(),
    }


def serialize_reviews_jsonl(reviews: list[dict[str, Any]]) -> str:
    lines = [json.dumps(record, ensure_ascii=False) for record in reviews]
    return "\n".join(lines) + ("\n" if lines else "")


def export_reviews_jsonl(
    reviews: list[dict[str, Any]],
    *,
    output_dir: Path | str | None = None,
    filename: str | None = None,
) -> Path:
    """Write human review records to eval/human_reviews/."""
    out_dir = resolve_path(output_dir or DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        filename = f"human_reviews_{stamp}.jsonl"

    path = out_dir / filename
    path.write_text(serialize_reviews_jsonl(reviews), encoding="utf-8")
    return path
