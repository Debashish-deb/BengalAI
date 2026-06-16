"""Pronunciation rules engine — JSON-driven, no Dart runtime."""

from __future__ import annotations

from banglaai_services.voice.assets import TtsKnowledgeBundle, bundle_code_mixed_rules
from banglaai_services.voice.normalize import apply_word_replacements
from banglaai_services.voice.types import PronunciationOverride


_GLOSSARY_ORDER = (
    "bangla_names",
    "bangla_places",
    "bangla_acronyms",
    "bangla_numbers",
    "bangla_dates",
    "bangla_currency",
    "bangla_code_mixed",
    "english_acronyms",
    "english_numbers",
    "english_dates",
)


def apply_pronunciation_rules(
    text: str,
    bundle: TtsKnowledgeBundle,
) -> tuple[str, list[PronunciationOverride]]:
    overrides: list[PronunciationOverride] = []
    result = text

    code_mixed = bundle_code_mixed_rules(bundle.pronunciation_rules)
    if code_mixed:
        result, applied = apply_word_replacements(result, code_mixed, case_insensitive_latin=True)
        overrides.extend(
            PronunciationOverride(a["surface"], a["pronunciation"], "code_mixed")
            for a in applied
        )

    for glossary_name in _GLOSSARY_ORDER:
        glossary = bundle.glossary_maps.get(glossary_name, {})
        if not glossary:
            continue
        case_insensitive = glossary_name.startswith("english_") or glossary_name == "bangla_code_mixed"
        result, applied = apply_word_replacements(
            result,
            glossary,
            case_insensitive_latin=case_insensitive,
        )
        overrides.extend(
            PronunciationOverride(a["surface"], a["pronunciation"], glossary_name)
            for a in applied
        )

    return result, overrides


def pronunciation_rule_summary(bundle: TtsKnowledgeBundle) -> dict[str, int]:
    return {
        "code_mixed": len(bundle_code_mixed_rules(bundle.pronunciation_rules)),
        **{name: len(bundle.glossary_maps.get(name, {})) for name in _GLOSSARY_ORDER},
    }
