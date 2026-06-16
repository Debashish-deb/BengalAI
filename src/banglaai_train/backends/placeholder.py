"""Default no-op backend — config validation only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from banglaai_core.paths import resolve_path
from banglaai_core.tracking import RunMetadata
from banglaai_train.backends.base import TrainingBackend

_REQUIRED_BY_RUN_TYPE: dict[str, tuple[str, ...]] = {
    "cpt": ("base_model", "dataset_manifest", "output_dir", "hyperparameters"),
    "sft": ("base_checkpoint", "dataset_manifest", "output_dir", "hyperparameters"),
    "dpo": ("base_checkpoint", "dataset_manifest", "output_dir", "hyperparameters"),
}


class PlaceholderBackend(TrainingBackend):
    name = "placeholder"

    def validate_config(self, *, run_type: str, config: dict[str, Any]) -> dict[str, Any]:
        missing = _missing_fields(run_type, config)
        if missing:
            raise ValueError(f"Missing required config fields for {run_type}: {', '.join(missing)}")

        manifest = config.get("dataset_manifest")
        manifest_exists = bool(manifest and resolve_path(manifest).exists())

        return {
            "ready": True,
            "backend": self.name,
            "run_type": run_type,
            "manifest_exists": manifest_exists,
            "message": "Placeholder backend — use --dry-run or switch backend after GPU setup",
        }

    def train(
        self,
        *,
        run_type: str,
        config: dict[str, Any],
        metadata: RunMetadata,
        seed: int | None = None,
        output_dir: Path | None = None,
        resume_from_checkpoint: Path | None = None,
    ) -> RunMetadata:
        self.validate_config(run_type=run_type, config=config)
        raise SystemExit(
            f"{run_type.upper()} training backend is PLACEHOLDER. "
            "Set backend: huggingface in config after GPU setup. "
            "Use --dry-run to validate configuration."
        )


def _missing_fields(run_type: str, config: dict[str, Any]) -> list[str]:
    required = _REQUIRED_BY_RUN_TYPE.get(run_type)
    if required is None:
        raise ValueError(f"Unsupported run_type '{run_type}'")
    return [field for field in required if not config.get(field)]
