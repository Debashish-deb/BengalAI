#!/usr/bin/env python3
"""Batch evaluation worker — master plan Page 41."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from banglaai_eval.runner import run_suite  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="BanglaAI eval worker")
    parser.add_argument("--suite", action="append", required=True)
    parser.add_argument("--use-mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summaries = []
    for suite in args.suite:
        config = ROOT / "configs" / "eval" / f"{suite}.yaml"
        report = run_suite(config, dry_run=args.dry_run, use_mock=args.use_mock)
        summaries.append(
            {
                "suite_id": report["suite_id"],
                "status": report["status"],
                "pass_rate": report.get("pass_rate"),
                "report_path": report.get("report_path"),
            }
        )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
