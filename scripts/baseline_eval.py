#!/usr/bin/env python3
"""Run all seven BanglaAI eval suites and emit a consolidated baseline report (Page 27 gate)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from banglaai_core.paths import get_repo_root, resolve_path  # noqa: E402
from banglaai_eval.runner import run_suite  # noqa: E402

EVAL_SUITES: tuple[str, ...] = (
    "bangla_core_v001",
    "bangla_math_v001",
    "bangla_translation_v001",
    "bangla_news_style_v001",
    "bangla_tutor_v001",
    "bangla_safety_v001",
    "bangla_hallucination_v001",
)


def run_baseline(
    *,
    dry_run: bool = False,
    use_mock: bool = False,
    model: str | None = None,
    output_dir: Path | None = None,
) -> dict:
    repo = get_repo_root()
    suite_reports: list[dict] = []
    total_tasks = 0
    total_passed = 0

    for suite_id in EVAL_SUITES:
        config_path = repo / "configs" / "eval" / f"{suite_id}.yaml"
        report = run_suite(
            resolve_path(config_path),
            dry_run=dry_run,
            use_mock=use_mock,
            output_dir=output_dir,
        )
        if model:
            report["model"] = model
        suite_reports.append(report)
        total_tasks += int(report.get("task_count", 0))
        total_passed += int(report.get("passed_count", 0))

    overall_pass_rate = total_passed / max(total_tasks, 1) if not dry_run else None
    consolidated = {
        "gate": "page_27_baseline_eval",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "use_mock": use_mock,
        "model": model,
        "suite_count": len(EVAL_SUITES),
        "suites": suite_reports,
        "summary": {
            "total_tasks": total_tasks,
            "total_passed": total_passed if not dry_run else None,
            "overall_pass_rate": overall_pass_rate,
            "all_suites_validated": all(r.get("status") in {"validated", "passed", "failed"} for r in suite_reports),
        },
    }

    out_dir = output_dir or resolve_path("eval/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = consolidated["generated_at"][:10]
    suffix = "dry_run" if dry_run else ("mock" if use_mock else "live")
    report_path = out_dir / f"baseline_gate_page27_{stamp}_{suffix}.json"
    report_path.write_text(json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")
    consolidated["report_path"] = str(report_path)
    return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(description="BanglaAI Page 27 baseline eval gate")
    parser.add_argument("--model", help="Model checkpoint or alias (for reporting)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate configs/tasks only")
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Score suites with mock inference (no live endpoint)",
    )
    args = parser.parse_args()

    report = run_baseline(
        dry_run=args.dry_run,
        use_mock=args.use_mock,
        model=args.model,
        output_dir=resolve_path(args.output_dir) if args.output_dir else None,
    )
    summary = report["summary"]
    print(
        f"Baseline gate | suites: {report['suite_count']} | "
        f"dry_run: {report['dry_run']} | use_mock: {report['use_mock']} | "
        f"tasks: {summary['total_tasks']} | "
        f"pass_rate: {summary.get('overall_pass_rate')} | "
        f"report: {report['report_path']}"
    )


if __name__ == "__main__":
    main()
