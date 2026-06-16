"""Repository root detection."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def get_repo_root() -> Path:
    env_root = os.environ.get("BANGLAAI_ROOT")
    if env_root:
        return Path(env_root).resolve()
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs" / "project.yaml").exists():
            return parent
    raise RuntimeError("Could not locate BanglaAI repository root")


def resolve_path(value: str | Path, *, base: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    root = base or get_repo_root()
    return (root / path).resolve()
