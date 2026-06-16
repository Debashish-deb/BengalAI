"""Load canonical project configuration."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from banglaai_core.paths import get_repo_root, resolve_path


def _merge_profile(config: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    merged = dict(config)
    for section in ("compute", "storage", "training", "serving"):
        if section in profile and isinstance(profile[section], dict):
            merged[section] = {**merged.get(section, {}), **profile[section]}
    return merged


@lru_cache(maxsize=1)
def load_project_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or get_repo_root() / "configs" / "project.yaml"
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    profile_path = os.environ.get("BANGLAAI_COMPUTE_PROFILE", "").strip()
    if profile_path:
        profile_file = resolve_path(profile_path)
        with profile_file.open(encoding="utf-8") as handle:
            profile = yaml.safe_load(handle) or {}
        config = _merge_profile(config, profile)

    return config


def storage_path(key: str, config: dict[str, Any] | None = None) -> Path:
    cfg = config or load_project_config()
    storage = cfg.get("storage", {})
    value = storage.get(key)
    if not value:
        raise KeyError(f"storage.{key} not configured")
    return resolve_path(value)
