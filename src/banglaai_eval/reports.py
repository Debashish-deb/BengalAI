"""Eval report discovery — master plan Pages 41–43."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from banglaai_core.paths import get_repo_root, resolve_path

DEFAULT_REPORTS_DIR = "eval/reports"
DEFAULT_RUNS_DIR = "runs"


def _load_run_index(runs_dir: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if not runs_dir.exists():
        return index
    for path in runs_dir.glob("eval_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        run_id = data.get("run_id")
        if run_id:
            index[run_id] = data
    return index


def list_eval_reports(
    *,
    reports_dir: Path | str | None = None,
    runs_dir: Path | str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return recent eval reports newest-first."""
    report_root = resolve_path(reports_dir or DEFAULT_REPORTS_DIR)
    run_root = resolve_path(runs_dir or DEFAULT_RUNS_DIR)
    if not report_root.exists():
        return []

    run_index = _load_run_index(run_root)
    items: list[dict[str, Any]] = []

    paths = sorted(report_root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if limit is not None:
        paths = paths[:limit]

    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        results = data.get("results") or []
        human_review_count = sum(1 for row in results if row.get("needs_human_review"))

        run_meta = run_index.get(data.get("run_id", ""), {})
        items.append(
            {
                "filename": path.name,
                "path": str(path),
                "suite_id": data.get("suite_id"),
                "version": data.get("version"),
                "status": data.get("status"),
                "pass_rate": data.get("pass_rate"),
                "passed_count": data.get("passed_count"),
                "task_count": data.get("task_count"),
                "needs_human_review_count": human_review_count,
                "generated_at": data.get("generated_at"),
                "run_id": data.get("run_id"),
                "use_mock": data.get("use_mock"),
                "dry_run": data.get("dry_run"),
                "run": {
                    "started_at": run_meta.get("started_at"),
                    "finished_at": run_meta.get("finished_at"),
                    "config_path": run_meta.get("config_path"),
                    "git_commit": run_meta.get("git_commit"),
                    "metrics": run_meta.get("metrics"),
                }
                if run_meta
                else None,
            }
        )

    return items


def load_eval_report(path: Path | str) -> dict[str, Any]:
    report_path = resolve_path(path)
    return json.loads(report_path.read_text(encoding="utf-8"))
