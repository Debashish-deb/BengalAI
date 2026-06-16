"""Phonetic lexicon lookup and application."""

from __future__ import annotations

from typing import Any

from banglaai_services.voice.assets import TtsKnowledgeBundle
from banglaai_services.voice.normalize import apply_word_replacements
from banglaai_services.voice.types import PronunciationOverride


def build_lexicon_rules(bundle: TtsKnowledgeBundle) -> dict[str, str]:
    """Merge reviewed overlay on top of simple lexicon map."""
    rules = dict(bundle.phonetic_lexicon)
    rules.update(bundle.reviewed_lexicon)
    return rules


def apply_lexicon(
    text: str,
    bundle: TtsKnowledgeBundle,
) -> tuple[str, list[PronunciationOverride]]:
    rules = build_lexicon_rules(bundle)
    if not rules:
        return text, []

    merged: dict[str, str] = {}
    for surface, pronunciation in rules.items():
        if pronunciation and pronunciation != surface:
            merged[surface] = pronunciation

    updated, applied = apply_word_replacements(text, merged)
    overrides = [
        PronunciationOverride(surface=item["surface"], pronunciation=item["pronunciation"], source="lexicon")
        for item in applied
    ]
    return updated, overrides


def lexicon_hints_for_text(text: str, bundle: TtsKnowledgeBundle) -> list[dict[str, Any]]:
    """Return lexicon metadata for words present in text (even if unchanged)."""
    hints: list[dict[str, Any]] = []
    rules = build_lexicon_rules(bundle)
    for surface, pronunciation in rules.items():
        if surface in text:
            hints.append(
                {
                    "surface": surface,
                    "pronunciation": pronunciation,
                    "changed": pronunciation != surface and surface in text,
                }
            )
    return hints
