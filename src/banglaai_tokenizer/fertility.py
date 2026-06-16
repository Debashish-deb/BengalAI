"""Tokenizer fertility analysis — master plan Page 22."""

from __future__ import annotations

import re
from dataclasses import dataclass

from banglaai_core.paths import resolve_path

_BENGALI = re.compile(r"[\u0980-\u09FF]")


@dataclass
class FertilityReport:
    sample_count: int
    total_chars: int
    estimated_tokens: int
    fertility: float
    unknown_rate: float
    recommendation: str


def estimate_fertility(texts: list[str], *, vocab_size: int = 32000) -> FertilityReport:
    total_chars = sum(len(t) for t in texts)
    if total_chars == 0:
        return FertilityReport(0, 0, 0, 0.0, 1.0, "no_data")

    # Lightweight heuristic when tiktoken/SentencePiece not installed
    tokens = 0
    unknown = 0
    for text in texts:
        words = re.findall(r"[\u0980-\u09FF]+|[A-Za-z]+|\d+|[^\w\s]", text)
        for word in words:
            if _BENGALI.search(word):
                tokens += max(1, len(word) // 3)
            else:
                tokens += 1
            if len(word) > 20:
                unknown += 1

    fertility = tokens / max(total_chars, 1)
    unknown_rate = unknown / max(tokens, 1)
    if fertility < 1.5:
        rec = "use_base_tokenizer"
    elif fertility < 2.0:
        rec = "consider_bpe_extension"
    else:
        rec = "train_native_tokenizer_for_track_b"
    return FertilityReport(
        sample_count=len(texts),
        total_chars=total_chars,
        estimated_tokens=tokens,
        fertility=round(fertility, 3),
        unknown_rate=round(unknown_rate, 4),
        recommendation=rec,
    )


def analyze_corpus(staging_dir: str | None = None) -> FertilityReport:
    root = resolve_path(staging_dir or "data/staging")
    texts = [p.read_text(encoding="utf-8") for p in root.glob("*.txt")]
    return estimate_fertility(texts)
