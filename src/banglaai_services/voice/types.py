"""Voice pipeline datatypes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PronunciationOverride:
    surface: str
    pronunciation: str
    source: str


@dataclass(frozen=True)
class SpeechChunkDetail:
    index: int
    text: str
    speech_text: str
    char_count: int
    word_count: int
    pause_ms_after: int | None
    pronunciation_overrides: tuple[PronunciationOverride, ...]
    phonetic_hints: tuple[dict[str, Any], ...]
    fluency: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedSpeech:
    """Text staged for downstream TTS with normalization and chunk metadata."""

    raw: str
    normalized: str
    speech_text: str
    language: str
    response_mode: str
    model_alias: str
    chunks: list[str]
    chunk_details: list[SpeechChunkDetail]
    asset_paths: dict[str, str]
    asset_metadata: dict[str, Any]
    pipeline_stages: dict[str, Any]
    notes: str
    ready: bool = True


PreparedSpeechText = PreparedSpeech
