"""Abstract training backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from banglaai_core.tracking import RunMetadata


class TrainingBackend(ABC):
    """Adapter for CPT / SFT / DPO execution backends."""

    name: str

    @abstractmethod
    def validate_config(self, *, run_type: str, config: dict[str, Any]) -> dict[str, Any]:
        """Validate run configuration without launching training."""

    @abstractmethod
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
        """Execute training (or raise if prerequisites are missing)."""
