#!/usr/bin/env python3
"""Preference tuning (DPO) — master plan Page 30."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from banglaai_train.runner import build_parser, run_training  # noqa: E402


def main() -> None:
    args = build_parser("BanglaAI preference tuning (DPO)").parse_args()
    metadata = run_training(
        run_type="dpo",
        config_path=args.config,
        dry_run=args.dry_run,
        seed=args.seed,
        output_dir=args.output_dir,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    print(f"DPO run {metadata.run_id} → status={metadata.status}")


if __name__ == "__main__":
    main()
