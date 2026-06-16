"""Language identification — master plan Page 15."""

from __future__ import annotations

import re
from dataclasses import dataclass

from banglaai_normalize.normalize import bengali_script_ratio

_BENGALI_BLOCK = re.compile(r"[\u0980-\u09FF]")
_LATIN = re.compile(r"[A-Za-z]")
_BANGLISH_HINT = re.compile(r"\b(the|and|is|are|you|what|how)\b", re.I)


@dataclass
class LanguageDetection:
    language: str
    confidence: float
    bucket: str  # bn | bn_banglish | other


def detect_language(text: str, *, min_confidence: float = 0.85) -> LanguageDetection:
    stripped = text.strip()
    if len(stripped) < 50:
        ratio = bengali_script_ratio(stripped)
        if ratio >= 0.7:
            return LanguageDetection("bn", max(ratio, min_confidence), "bn")
        if ratio >= 0.3 and _BANGLISH_HINT.search(stripped):
            return LanguageDetection("bn", 0.75, "bn_banglish")
        return LanguageDetection("other", 1.0 - ratio, "other")

    bengali_chars = len(_BENGALI_BLOCK.findall(stripped))
    latin_chars = len(_LATIN.findall(stripped))
    total = max(bengali_chars + latin_chars, 1)
    bn_ratio = bengali_chars / total

    if bn_ratio >= 0.85:
        return LanguageDetection("bn", bn_ratio, "bn")
    if bn_ratio >= 0.45 and latin_chars > 0:
        return LanguageDetection("bn", bn_ratio, "bn_banglish")
    if bn_ratio >= min_confidence:
        return LanguageDetection("bn", bn_ratio, "bn")
    return LanguageDetection("other", 1.0 - bn_ratio, "other")
