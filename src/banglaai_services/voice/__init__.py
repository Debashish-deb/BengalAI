"""Voice / TTS integration for BanglaAI — full droid JSON knowledge pipeline."""

from banglaai_services.voice.config import (
    DEFAULT_VOICE_CONFIG,
    GlossaryPaths,
    VoiceAssetPaths,
    load_json_asset,
    load_voice_config,
    resolve_external_root,
    resolve_glossary_paths,
    resolve_voice_assets,
    validate_voice_assets,
)
from banglaai_services.voice.chunking import chunk_text_for_speech as _chunk_text_for_speech
from banglaai_services.voice.normalize import normalize_for_speech, with_bangla_terminal
from banglaai_services.voice.prepare import (
    prepare_text_for_tts,
    prepared_speech_to_dict,
    voice_constraints_for_mode,
    voice_readiness_report,
)
from banglaai_services.voice.types import PreparedSpeech, PreparedSpeechText

__all__ = [
    "DEFAULT_VOICE_CONFIG",
    "GlossaryPaths",
    "PreparedSpeech",
    "PreparedSpeechText",
    "VoiceAssetPaths",
    "load_json_asset",
    "load_voice_config",
    "normalize_for_speech",
    "prepare_text_for_tts",
    "prepared_speech_to_dict",
    "resolve_external_root",
    "resolve_glossary_paths",
    "resolve_voice_assets",
    "validate_voice_assets",
    "voice_constraints_for_mode",
    "voice_readiness_report",
    "with_bangla_terminal",
    "chunk_text_for_speech",
]


def chunk_text_for_speech(
    text: str,
    *,
    max_chars: int | None = None,
    hard_max_chars: int | None = None,
    config=None,
) -> list[str]:
    """Backward-compatible chunk helper using configured droid assets."""
    from banglaai_services.voice.assets import load_tts_knowledge

    cfg = config or load_voice_config()
    bundle = load_tts_knowledge(cfg)
    return _chunk_text_for_speech(
        text,
        bundle=bundle,
        max_chars=max_chars,
        hard_max_chars=hard_max_chars,
    )
