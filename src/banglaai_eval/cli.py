"""CLI for evaluation harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from banglaai_core.paths import resolve_path
from banglaai_eval.runner import run_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="BanglaAI evaluation harness")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-mock", action="store_true")
    args = parser.parse_args()

    report = run_suite(
        resolve_path(args.config),
        dry_run=args.dry_run,
        output_dir=resolve_path(args.output_dir) if args.output_dir else None,
        use_mock=args.use_mock,
    )
    summary = {k: v for k, v in report.items() if k != "results"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
