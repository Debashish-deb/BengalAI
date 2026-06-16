"""Quality filtering — master plan Page 17."""

from __future__ import annotations

import re
from dataclasses import dataclass

from banglaai_normalize.normalize import bengali_script_ratio

_DOMAIN_BLACKLIST = re.compile(
    r"(viagra|casino|click here|buy now|xxx|porn|seo optimization hack)",
    re.I,
)


@dataclass
class QualityResult:
    accepted: bool
    reason: str


def quality_filter(
    text: str,
    *,
    min_length: int = 100,
    max_length: int = 1_000_000,
    min_alpha_ratio: float = 0.6,
    min_script_ratio: float = 0.7,
) -> QualityResult:
    if len(text) < min_length:
        return QualityResult(False, "too_short")
    if len(text) > max_length:
        return QualityResult(False, "too_long")
    content_len = sum(1 for ch in text if not ch.isspace())
    alpha = sum(1 for ch in text if ch.isalpha() or ("\u0980" <= ch <= "\u09ff"))
    if alpha / max(content_len, 1) < min_alpha_ratio:
        return QualityResult(False, "low_alpha_ratio")
    if bengali_script_ratio(text) < min_script_ratio:
        return QualityResult(False, "low_bengali_script_ratio")
    if _has_excessive_repetition(text):
        return QualityResult(False, "repetition")
    if _DOMAIN_BLACKLIST.search(text):
        return QualityResult(False, "domain_blacklist")
    return QualityResult(True, "accepted")


def _has_excessive_repetition(text: str, n: int = 10, max_count: int = 3) -> bool:
    tokens = text.split()
    if len(tokens) < n:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] > max_count:
            return True
    return False
