"""Experiment run metadata — master plan Page 26."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from banglaai_core.paths import get_repo_root, resolve_path


@dataclass
class RunMetadata:
    run_id: str
    run_type: str
    started_at: str
    git_commit: str
    config_path: str
    config_hash: str
    dataset_manifest_hash: str | None = None
    base_model_hash: str | None = None
    seed: int | None = None
    hardware: dict[str, Any] = field(default_factory=dict)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    status: str = "started"
    finished_at: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def create(
        cls,
        *,
        run_type: str,
        config_path: Path,
        config: dict[str, Any],
        seed: int | None = None,
        dataset_manifest_hash: str | None = None,
    ) -> "RunMetadata":
        config_bytes = json.dumps(config, sort_keys=True).encode("utf-8")
        return cls(
            run_id=str(uuid.uuid4()),
            run_type=run_type,
            started_at=datetime.now(timezone.utc).isoformat(),
            git_commit=_git_commit(),
            config_path=str(config_path),
            config_hash=hashlib.sha256(config_bytes).hexdigest(),
            dataset_manifest_hash=dataset_manifest_hash,
            base_model_hash=config.get("base_model_hash"),
            seed=seed or config.get("hyperparameters", {}).get("seed"),
            hyperparameters=config.get("hyperparameters", {}),
        )

    def finish(self, *, status: str = "completed", metrics: dict[str, Any] | None = None) -> None:
        self.status = status
        self.finished_at = datetime.now(timezone.utc).isoformat()
        if metrics:
            self.metrics.update(metrics)


def write_run_report(metadata: RunMetadata, output_dir: Path | None = None) -> Path:
    root = get_repo_root()
    out = output_dir or resolve_path("runs")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{metadata.run_type}_{metadata.run_id}.json"
    path.write_text(json.dumps(asdict(metadata), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=get_repo_root(),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except OSError:
        pass
    return "unknown"
