"""Load and cache droid TTS JSON knowledge bundles."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from banglaai_services.voice.config import (
    GlossaryPaths,
    VoiceAssetPaths,
    load_json_asset,
    load_voice_config,
    resolve_glossary_paths,
    resolve_voice_assets,
)

APPROVED_LEXICON_STATUSES = frozenset(
    {
        "accepted",
        "approved",
        "curated",
        "human_reviewed",
        "production",
        "production_ready",
        "ready",
        "reviewed",
        "validated",
    }
)

_LEXICON_FALLBACK = "lib/core/tts/shared/improved_bangla_phonetic_lexicon.json"


@dataclass
class TtsKnowledgeBundle:
    config: dict[str, Any]
    assets: VoiceAssetPaths
    glossary: GlossaryPaths
    phoneme_guide: dict[str, Any] = field(default_factory=dict)
    phonetic_lexicon: dict[str, str] = field(default_factory=dict)
    reviewed_lexicon: dict[str, str] = field(default_factory=dict)
    pronunciation_rules: dict[str, Any] = field(default_factory=dict)
    fluency_rules: dict[str, Any] = field(default_factory=dict)
    pause_profile: dict[str, Any] = field(default_factory=dict)
    chunking_policy: dict[str, Any] = field(default_factory=dict)
    glossary_maps: dict[str, dict[str, str]] = field(default_factory=dict)
    load_stats: dict[str, Any] = field(default_factory=dict)


def _load_simple_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    payload = load_json_asset(path)
    rules: dict[str, str] = {}
    for key, value in payload.items():
        if isinstance(value, str):
            rules[key.strip()] = value.strip()
        elif isinstance(value, dict):
            pronunciation = str(value.get("pronunciation", "")).strip()
            surface = str(value.get("surface", key)).strip()
            status = str(value.get("status", "")).strip()
            if not pronunciation:
                continue
            if pronunciation != surface or status in APPROVED_LEXICON_STATUSES:
                rules[surface] = pronunciation
    return rules


def _load_reviewed_lexicon(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    payload = load_json_asset(path)
    rules: dict[str, str] = {}

    def _consume(entries: dict[str, Any]) -> None:
        for key, value in entries.items():
            if not isinstance(value, dict):
                continue
            status = str(value.get("status", "")).strip()
            if status and status not in APPROVED_LEXICON_STATUSES:
                continue
            surface = str(value.get("surface", key)).strip()
            pronunciation = str(value.get("pronunciation", "")).strip()
            if surface and pronunciation and pronunciation != surface:
                rules[surface] = pronunciation

    global_entries = payload.get("global", {})
    if isinstance(global_entries, dict):
        _consume(global_entries)

    publishers = payload.get("publishers", {})
    if isinstance(publishers, dict):
        for pub_payload in publishers.values():
            if isinstance(pub_payload, dict):
                entries = pub_payload.get("entries", pub_payload)
                if isinstance(entries, dict):
                    _consume(entries)
    return rules


def _lexicon_fallback(external_root: Path, primary: Path | None) -> Path | None:
    if primary and primary.is_file() and primary.stat().st_size > 4:
        return primary
    fallback = (external_root / _LEXICON_FALLBACK).resolve()
    return fallback if fallback.is_file() else primary


def load_tts_knowledge(config: dict[str, Any] | None = None) -> TtsKnowledgeBundle:
    cfg = config or load_voice_config()
    assets = resolve_voice_assets(cfg)
    glossary_paths = resolve_glossary_paths(cfg)
    external_root = Path(cfg.get("external", {}).get("local_path", "external/droid-news-server"))
    if not external_root.is_absolute():
        from banglaai_core.paths import resolve_path

        external_root = resolve_path(str(external_root))

    lexicon_path = _lexicon_fallback(external_root, assets.phonetic_lexicon)
    phonetic_lexicon = _load_simple_map(lexicon_path)
    reviewed_lexicon = _load_reviewed_lexicon(assets.phonetic_lexicon_reviewed)

    glossary_maps: dict[str, dict[str, str]] = {}
    glossary_counts: dict[str, int] = {}
    for name, path in glossary_paths.as_dict().items():
        if path and path.is_file():
            payload = load_json_asset(path)
            glossary_maps[name] = {
                str(k).strip(): str(v).strip() for k, v in payload.items() if str(k).strip()
            }
            glossary_counts[name] = len(glossary_maps[name])

    pronunciation_rules = _safe_load_dict(assets.pronunciation_rules)
    bundle = TtsKnowledgeBundle(
        config=cfg,
        assets=assets,
        glossary=glossary_paths,
        phoneme_guide=_safe_load_dict(assets.phoneme_guide),
        phonetic_lexicon=phonetic_lexicon,
        reviewed_lexicon=reviewed_lexicon,
        pronunciation_rules=pronunciation_rules,
        fluency_rules=_safe_load_dict(assets.fluency_rules),
        pause_profile=_safe_load_dict(assets.pause_profile),
        chunking_policy=_safe_load_dict(assets.chunking_policy),
        glossary_maps=glossary_maps,
        load_stats={
            "phonetic_lexicon_entries": len(phonetic_lexicon),
            "reviewed_lexicon_entries": len(reviewed_lexicon),
            "glossary_entry_counts": glossary_counts,
            "code_mixed_rules": len(bundle_code_mixed_rules(pronunciation_rules)),
        },
    )
    return bundle


def _safe_load_dict(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    return load_json_asset(path)


def bundle_code_mixed_rules(pronunciation_rules: dict[str, Any]) -> dict[str, str]:
    raw = pronunciation_rules.get("knownCodeMixedPronunciations", {})
    if not isinstance(raw, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip()}


@lru_cache(maxsize=4)
def get_cached_knowledge(config_path: str) -> TtsKnowledgeBundle:
    return load_tts_knowledge(load_voice_config(Path(config_path)))
