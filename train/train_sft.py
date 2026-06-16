#!/usr/bin/env python3
"""Supervised fine-tuning — master plan Page 29."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from banglaai_train.runner import build_parser, run_training  # noqa: E402


def main() -> None:
    args = build_parser("BanglaAI supervised fine-tuning").parse_args()
    metadata = run_training(
        run_type="sft",
        config_path=args.config,
        dry_run=args.dry_run,
        seed=args.seed,
        output_dir=args.output_dir,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    print(f"SFT run {metadata.run_id} → status={metadata.status}")


if __name__ == "__main__":
    main()
