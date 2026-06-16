#!/usr/bin/env python3
"""Full evaluation runner — master plan Page 33."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from banglaai_core.paths import resolve_path  # noqa: E402
from banglaai_eval.runner import run_suite  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BanglaAI evaluation suite")
    parser.add_argument("--model", help="Model checkpoint or alias (for reporting)")
    parser.add_argument("--suite", default="bangla_core_v001")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-mock", action="store_true")
    args = parser.parse_args()

    config_path = args.config or ROOT / "configs" / "eval" / f"{args.suite}.yaml"
    report = run_suite(
        resolve_path(config_path),
        dry_run=args.dry_run,
        output_dir=resolve_path(args.output_dir) if args.output_dir else None,
        use_mock=args.use_mock,
    )
    if args.model:
        report["model"] = args.model
    print(
        f"Suite: {report['suite_id']} | status: {report['status']} | "
        f"tasks: {report['task_count']} | pass_rate: {report.get('pass_rate')}"
    )


if __name__ == "__main__":
    main()
