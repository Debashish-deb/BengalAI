"""Bangla text normalization — master plan Page 14."""

from __future__ import annotations

import re
import unicodedata

_BENGALI_CHARS = re.compile(r"[\u0980-\u09FF]")
_INVISIBLE_CHARS = re.compile(r"[\u200B-\u200D\uFEFF\u00AD]")
_OCR_ARTIFACTS = re.compile(r"(.)\1{4,}")
_BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_ASCII_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

# Punctuation normalization map (ASCII/Bengali variants → standard forms)
_PUNCT_MAP = {
    "??": "?",
    "!!": "!",
    "..": ".",
    "…": ".",
    "।।": "।",
    ",": ",",
    "，": ",",
}


def remove_invisible_chars(text: str) -> str:
    return _INVISIBLE_CHARS.sub("", text)


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_punctuation(text: str) -> str:
    for src, dst in _PUNCT_MAP.items():
        text = text.replace(src, dst)
    text = re.sub(r"[\.]{2,}", "…", text)
    text = re.sub(r"\s*([।?!])\s*", r"\1 ", text)
    return text.strip()


def normalize_bengali_numerals(text: str, *, to_ascii: bool = True) -> str:
    if to_ascii:
        return text.translate(_BENGALI_DIGITS)
    return text.translate(_ASCII_DIGITS)


def bengali_script_ratio(text: str) -> float:
    if not text:
        return 0.0
    content = [ch for ch in text if not ch.isspace()]
    if not content:
        return 0.0
    bengali_count = sum(1 for ch in content if _BENGALI_CHARS.match(ch))
    return bengali_count / len(content)


def has_ocr_artifacts(text: str) -> bool:
    return bool(_OCR_ARTIFACTS.search(text))


def clean_ocr_artifacts(text: str) -> str:
    return _OCR_ARTIFACTS.sub(r"\1\1", text)


def normalize_bangla(text: str, *, numerals_to_ascii: bool = True) -> str:
    text = unicodedata.normalize("NFC", text)
    text = remove_invisible_chars(text)
    text = normalize_punctuation(text)
    text = clean_ocr_artifacts(text)
    text = normalize_bengali_numerals(text, to_ascii=numerals_to_ascii)
    text = normalize_whitespace(text)
    return text
