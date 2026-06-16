"""Voice configuration and asset path resolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from banglaai_core.paths import get_repo_root, resolve_path

DEFAULT_VOICE_CONFIG = get_repo_root() / "configs" / "voice.yaml"

_ASSET_KEYS = (
    "phoneme_guide",
    "phonetic_lexicon",
    "phonetic_lexicon_reviewed",
    "pronunciation_rules",
    "fluency_rules",
    "pause_profile",
    "chunking_policy",
)

_GLOSSARY_KEYS = (
    "bangla_acronyms",
    "bangla_names",
    "bangla_places",
    "bangla_numbers",
    "bangla_dates",
    "bangla_currency",
    "bangla_code_mixed",
    "english_acronyms",
    "english_numbers",
    "english_dates",
)


@dataclass(frozen=True)
class VoiceAssetPaths:
    """Resolved paths to droid-news-server TTS runtime JSON assets."""

    phoneme_guide: Path | None
    phonetic_lexicon: Path | None
    phonetic_lexicon_reviewed: Path | None
    pronunciation_rules: Path | None
    fluency_rules: Path | None
    pause_profile: Path | None
    chunking_policy: Path | None

    def as_dict(self) -> dict[str, Path | None]:
        return {key: getattr(self, key) for key in _ASSET_KEYS}

    def existing(self) -> dict[str, Path]:
        return {
            name: path
            for name, path in self.as_dict().items()
            if path is not None and path.is_file()
        }


@dataclass(frozen=True)
class GlossaryPaths:
    bangla_acronyms: Path | None = None
    bangla_names: Path | None = None
    bangla_places: Path | None = None
    bangla_numbers: Path | None = None
    bangla_dates: Path | None = None
    bangla_currency: Path | None = None
    bangla_code_mixed: Path | None = None
    english_acronyms: Path | None = None
    english_numbers: Path | None = None
    english_dates: Path | None = None

    def as_dict(self) -> dict[str, Path | None]:
        return {key: getattr(self, key) for key in _GLOSSARY_KEYS}

    def existing(self) -> dict[str, Path]:
        return {
            name: path
            for name, path in self.as_dict().items()
            if path is not None and path.is_file()
        }


def load_voice_config(path: Path | None = None) -> dict[str, Any]:
    env_path = os.environ.get("BANGLAAI_VOICE_CONFIG")
    config_path = path or (Path(env_path) if env_path else DEFAULT_VOICE_CONFIG)
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_external_root(config: dict[str, Any]) -> Path:
    external = config.get("external", {})
    local_path = external.get("local_path", "external/droid-news-server")
    return resolve_path(local_path)


def _resolve_relative(external_root: Path, rel: str | None) -> Path | None:
    if not rel:
        return None
    path = Path(rel)
    if path.is_absolute():
        return path
    return (external_root / path).resolve()


def resolve_voice_assets(config: dict[str, Any]) -> VoiceAssetPaths:
    external_root = resolve_external_root(config)
    assets = config.get("assets", {})
    return VoiceAssetPaths(
        phoneme_guide=_resolve_relative(external_root, assets.get("phoneme_guide")),
        phonetic_lexicon=_resolve_relative(external_root, assets.get("phonetic_lexicon")),
        phonetic_lexicon_reviewed=_resolve_relative(
            external_root, assets.get("phonetic_lexicon_reviewed")
        ),
        pronunciation_rules=_resolve_relative(external_root, assets.get("pronunciation_rules")),
        fluency_rules=_resolve_relative(external_root, assets.get("fluency_rules")),
        pause_profile=_resolve_relative(external_root, assets.get("pause_profile")),
        chunking_policy=_resolve_relative(external_root, assets.get("chunking_policy")),
    )


def resolve_glossary_paths(config: dict[str, Any]) -> GlossaryPaths:
    external_root = resolve_external_root(config)
    glossary = config.get("glossary", {})
    return GlossaryPaths(
        **{
            key: _resolve_relative(external_root, glossary.get(key))
            for key in _GLOSSARY_KEYS
        }
    )


def load_json_asset(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def validate_voice_assets(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate configured JSON assets exist and parse as objects."""
    cfg = config or load_voice_config()
    assets = resolve_voice_assets(cfg)
    glossary = resolve_glossary_paths(cfg)
    pipeline = cfg.get("pipeline", {})
    details: dict[str, Any] = {}
    valid_count = 0

    for name, path in assets.as_dict().items():
        if path is None:
            details[name] = {"status": "not_configured", "path": None}
            continue
        if not path.is_file():
            details[name] = {"status": "missing", "path": str(path)}
            continue
        try:
            payload = load_json_asset(path)
            details[name] = {
                "status": "ok",
                "path": str(path),
                "schema_version": payload.get("schemaVersion"),
                "config_version": payload.get("configVersion"),
                "language": payload.get("language"),
            }
            valid_count += 1
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            details[name] = {"status": "invalid", "path": str(path), "error": str(exc)}

    glossary_details: dict[str, Any] = {}
    for name, path in glossary.as_dict().items():
        if path is None:
            glossary_details[name] = {"status": "not_configured", "path": None}
            continue
        if not path.is_file():
            glossary_details[name] = {"status": "missing", "path": str(path)}
            continue
        try:
            payload = load_json_asset(path)
            glossary_details[name] = {
                "status": "ok",
                "path": str(path),
                "entry_count": len(payload),
            }
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            glossary_details[name] = {"status": "invalid", "path": str(path), "error": str(exc)}

    return {
        "assets_validated": valid_count,
        "assets_total": len(_ASSET_KEYS),
        "details": details,
        "glossary": glossary_details,
        "pipeline_flags": pipeline,
        "all_required_present": valid_count >= 3,
    }
