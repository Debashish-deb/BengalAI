"""Unified training runner with experiment tracking."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from banglaai_core.paths import resolve_path
from banglaai_core.tracking import RunMetadata, write_run_report
from banglaai_train.backends import get_backend


def load_config(path: Path) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_training(
    *,
    run_type: str,
    config_path: Path,
    dry_run: bool = False,
    seed: int | None = None,
    output_dir: Path | None = None,
    resume_from_checkpoint: Path | None = None,
) -> RunMetadata:
    config = load_config(config_path)
    manifest_hash = None
    manifest = config.get("dataset_manifest")
    if manifest:
        manifest_path = resolve_path(manifest)
        if manifest_path.exists():
            from banglaai_registry.manifest import sha256_file

            manifest_hash = sha256_file(manifest_path)

    metadata = RunMetadata.create(
        run_type=run_type,
        config_path=resolve_path(config_path),
        config=config,
        seed=seed,
        dataset_manifest_hash=manifest_hash,
    )

    backend_name = config.get("backend", "placeholder")
    backend = get_backend(backend_name)

    if dry_run:
        validation = backend.validate_config(run_type=run_type, config=config)
        metadata.finish(status="dry_run_validated", metrics=validation)
        write_run_report(metadata, resolve_path("runs"))
        return metadata

    metadata = backend.train(
        run_type=run_type,
        config=config,
        metadata=metadata,
        seed=seed,
        output_dir=output_dir,
        resume_from_checkpoint=resume_from_checkpoint,
    )
    write_run_report(metadata, resolve_path("runs"))
    return metadata


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser
