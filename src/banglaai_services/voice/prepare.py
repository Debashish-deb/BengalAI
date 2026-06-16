"""Orchestrate full TTS text preparation pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from banglaai_services.voice.assets import TtsKnowledgeBundle, load_tts_knowledge
from banglaai_services.voice.chunking import chunk_policy_metadata, chunk_text_for_speech
from banglaai_services.voice.config import (
    DEFAULT_VOICE_CONFIG,
    load_voice_config,
    resolve_external_root,
    resolve_voice_assets,
    validate_voice_assets,
)
from banglaai_services.voice.fluency import analyze_chunk_fluency, fluency_constraints_for_prompt
from banglaai_services.voice.lexicon import apply_lexicon
from banglaai_services.voice.normalize import count_words, normalize_for_speech
from banglaai_services.voice.pronunciation import apply_pronunciation_rules, pronunciation_rule_summary
from banglaai_services.voice.types import PreparedSpeech, PreparedSpeechText, PronunciationOverride, SpeechChunkDetail


def _pipeline_flags(config: dict[str, Any]) -> dict[str, bool]:
    pipeline = config.get("pipeline", {})
    return {
        "apply_lexicon": bool(pipeline.get("apply_lexicon", True)),
        "apply_pronunciation_rules": bool(pipeline.get("apply_pronunciation_rules", True)),
        "apply_fluency_pauses": bool(pipeline.get("apply_fluency_pauses", True)),
        "attach_phoneme_guide": bool(pipeline.get("attach_phoneme_guide", True)),
    }


def _glossary_acronyms(bundle: TtsKnowledgeBundle) -> dict[str, str]:
    return dict(bundle.glossary_maps.get("bangla_acronyms", {}))


def apply_speech_pipeline(
    text: str,
    *,
    bundle: TtsKnowledgeBundle,
    language: str | None = None,
) -> tuple[str, str, list[PronunciationOverride], dict[str, Any]]:
    flags = _pipeline_flags(bundle.config)
    glossary = _glossary_acronyms(bundle)

    normalized = normalize_for_speech(text, language=language, glossary_acronyms=glossary)
    speech_text = normalized
    all_overrides: list[PronunciationOverride] = []

    if flags["apply_pronunciation_rules"]:
        speech_text, overrides = apply_pronunciation_rules(speech_text, bundle)
        all_overrides.extend(overrides)

    if flags["apply_lexicon"]:
        speech_text, overrides = apply_lexicon(speech_text, bundle)
        all_overrides.extend(overrides)

    stages = {
        "normalization": True,
        "pronunciation_rules": flags["apply_pronunciation_rules"],
        "lexicon": flags["apply_lexicon"],
        "fluency_pauses": flags["apply_fluency_pauses"],
        "overrides_applied": len(all_overrides),
        "pronunciation_rule_counts": pronunciation_rule_summary(bundle),
        "lexicon_stats": bundle.load_stats,
    }
    return normalized, speech_text, all_overrides, stages


def _build_chunk_details(
    display_chunks: list[str],
    speech_chunks: list[str],
    bundle: TtsKnowledgeBundle,
    global_overrides: list[PronunciationOverride],
) -> list[SpeechChunkDetail]:
    flags = _pipeline_flags(bundle.config)
    details: list[SpeechChunkDetail] = []

    for index, (display, speech) in enumerate(zip(display_chunks, speech_chunks)):
        chunk_overrides = [
            override
            for override in global_overrides
            if override.surface in display
            or override.pronunciation in speech
            or override.surface in speech
        ]
        fluency = (
            analyze_chunk_fluency(speech, bundle)
            if flags["apply_fluency_pauses"]
            else {"target_style": bundle.fluency_rules.get("targetStyle")}
        )
        details.append(
            SpeechChunkDetail(
                index=index,
                text=display,
                speech_text=speech,
                char_count=len(speech),
                word_count=count_words(speech),
                pause_ms_after=fluency.get("pause_ms_after"),
                pronunciation_overrides=tuple(chunk_overrides),
                phonetic_hints=tuple(
                    {
                        "surface": override.surface,
                        "pronunciation": override.pronunciation,
                        "source": override.source,
                    }
                    for override in chunk_overrides
                ),
                fluency=fluency,
                metadata={"changed_from_display": display != speech},
            )
        )
    return details


def prepare_text_for_tts(
    text: str,
    *,
    config: dict[str, Any] | None = None,
    language: str | None = None,
) -> PreparedSpeech:
    cfg = config or load_voice_config()
    bundle = load_tts_knowledge(cfg)
    llm_cfg = cfg.get("llm", {})
    engine_cfg = cfg.get("engine", {})
    assets = resolve_voice_assets(cfg)
    existing = assets.existing()
    validation = validate_voice_assets(cfg)

    lang = language or engine_cfg.get("default_language", "bn-BD")
    glossary = _glossary_acronyms(bundle)

    normalized, speech_text, overrides, stages = apply_speech_pipeline(
        text,
        bundle=bundle,
        language=lang,
    )

    display_chunks = chunk_text_for_speech(
        normalized,
        bundle=bundle,
        language=lang,
        glossary_acronyms=glossary,
        already_normalized=True,
    )
    speech_chunks = chunk_text_for_speech(
        speech_text,
        bundle=bundle,
        language=lang,
        glossary_acronyms=glossary,
        already_normalized=True,
    )

    chunk_details = _build_chunk_details(display_chunks, speech_chunks, bundle, overrides)
    ready = validation["all_required_present"] and bool(display_chunks or not text.strip())

    asset_metadata: dict[str, Any] = {
        "loaded_assets": list(existing.keys()),
        "chunking_policy": chunk_policy_metadata(bundle),
        "fluency_rules": {
            "config_version": bundle.fluency_rules.get("configVersion"),
            "target_style": bundle.fluency_rules.get("targetStyle"),
        },
        "pause_profile": {
            "config_version": bundle.pause_profile.get("configVersion"),
            "style": bundle.pause_profile.get("style"),
        },
    }
    if bundle.config.get("pipeline", {}).get("attach_phoneme_guide", True):
        asset_metadata["phoneme_guide"] = {
            "coverage": bundle.phoneme_guide.get("coverage"),
            "runtime_policy": bundle.phoneme_guide.get("runtimePolicy"),
        }

    notes = (
        "Full Python TTS prep: normalization, glossary/pronunciation rules, "
        "phonetic lexicon overlay, fluency pause hints, and chunking policy v2."
    )

    return PreparedSpeech(
        raw=text,
        normalized=normalized,
        speech_text=speech_text,
        language=lang,
        response_mode=llm_cfg.get("response_mode", "news_script"),
        model_alias=llm_cfg.get("model_alias", "banglaai-news-script"),
        chunks=speech_chunks,
        chunk_details=chunk_details,
        asset_paths={name: str(path) for name, path in existing.items()},
        asset_metadata=asset_metadata,
        pipeline_stages=stages,
        notes=notes,
        ready=ready,
    )


def voice_readiness_report(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_voice_config()
    external_root = resolve_external_root(cfg)
    assets = resolve_voice_assets(cfg)
    existing = assets.existing()
    validation = validate_voice_assets(cfg)
    api_cfg = cfg.get("api", {})
    pipeline = _pipeline_flags(cfg)

    try:
        bundle = load_tts_knowledge(cfg)
        knowledge_ok = True
        knowledge_stats = bundle.load_stats
    except Exception as exc:  # noqa: BLE001
        knowledge_ok = False
        knowledge_stats = {"error": str(exc)}

    missing = [
        name
        for name, path in assets.as_dict().items()
        if path is None or not path.is_file()
    ]

    return {
        "voice_pipeline": cfg.get("voice_pipeline", "deferred"),
        "config_path": str(
            Path(os.environ["BANGLAAI_VOICE_CONFIG"])
            if os.environ.get("BANGLAAI_VOICE_CONFIG")
            else DEFAULT_VOICE_CONFIG
        ),
        "external_repo_present": external_root.is_dir(),
        "external_repo_path": str(external_root),
        "assets_found": list(existing.keys()),
        "assets_missing": missing,
        "asset_validation": validation,
        "pipeline": pipeline,
        "knowledge_loaded": knowledge_ok,
        "knowledge_stats": knowledge_stats,
        "fluency_prompt_hint": fluency_constraints_for_prompt(bundle)
        if knowledge_ok
        else None,
        "normalization_ready": True,
        "pronunciation_ready": pipeline["apply_pronunciation_rules"],
        "lexicon_ready": pipeline["apply_lexicon"],
        "fluency_ready": pipeline["apply_fluency_pauses"],
        "chunking_ready": "chunking_policy" in existing,
        "ready_for_scaffold": external_root.is_dir() and len(existing) >= 3,
        "ready_for_prepare": validation["all_required_present"] and knowledge_ok,
        "api": {
            "enabled": bool(api_cfg.get("enabled", False)),
            "prepare_text": api_cfg.get("endpoints", {}).get(
                "prepare_text", "/v1/voice/prepare"
            ),
            "readiness": "/v1/voice/readiness",
        },
    }


def prepared_speech_to_dict(prepared: PreparedSpeech) -> dict[str, Any]:
    return {
        "object": "voice.prepared_speech",
        "raw": prepared.raw,
        "normalized": prepared.normalized,
        "speech_text": prepared.speech_text,
        "language": prepared.language,
        "response_mode": prepared.response_mode,
        "model_alias": prepared.model_alias,
        "chunks": prepared.chunks,
        "chunk_details": [
            {
                "index": chunk.index,
                "text": chunk.text,
                "speech_text": chunk.speech_text,
                "char_count": chunk.char_count,
                "word_count": chunk.word_count,
                "pause_ms_after": chunk.pause_ms_after,
                "pronunciation_overrides": [
                    {
                        "surface": item.surface,
                        "pronunciation": item.pronunciation,
                        "source": item.source,
                    }
                    for item in chunk.pronunciation_overrides
                ],
                "phonetic_hints": list(chunk.phonetic_hints),
                "fluency": chunk.fluency,
                "metadata": chunk.metadata,
            }
            for chunk in prepared.chunk_details
        ],
        "asset_paths": prepared.asset_paths,
        "asset_metadata": prepared.asset_metadata,
        "pipeline_stages": prepared.pipeline_stages,
        "notes": prepared.notes,
        "ready": prepared.ready,
    }


def voice_constraints_for_mode(config: dict[str, Any] | None = None) -> str:
    cfg = config or load_voice_config()
    bundle = load_tts_knowledge(cfg)
    return fluency_constraints_for_prompt(bundle)
