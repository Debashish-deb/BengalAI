"""Tests for banglaai_normalize with real Bengali examples."""

import unicodedata

from banglaai_normalize.normalize import (
    bengali_script_ratio,
    clean_ocr_artifacts,
    has_ocr_artifacts,
    normalize_bangla,
    normalize_bengali_numerals,
    normalize_whitespace,
    remove_invisible_chars,
)


def test_remove_zero_width_joiner():
    text = "বাং\u200bলা"
    assert remove_invisible_chars(text) == "বাংলা"


def test_bengali_script_ratio_pure_bangla():
    text = "আমি বাংলায় গANপ করি"
    ratio = bengali_script_ratio(text)
    assert ratio > 0.7


def test_normalize_bengali_numerals_to_ascii():
    text = "সংখ্যা ১২৩"
    assert normalize_bengali_numerals(text, to_ascii=True) == "সংখ্যা 123"


def test_normalize_bengali_numerals_to_bengali():
    text = "123"
    assert normalize_bengali_numerals(text, to_ascii=False) == "১২৩"


def test_clean_ocr_repeated_characters():
    noisy = "বাংলাaaaaa"
    assert has_ocr_artifacts(noisy)
    cleaned = clean_ocr_artifacts(noisy)
    assert "aaaaa" not in cleaned


def test_normalize_whitespace():
    text = "  আমি   বাংলায়   কথা   বলি  "
    assert normalize_whitespace(text) == "আমি বাংলায় কথা বলি"


def test_full_normalize_pipeline():
    raw = "  বাং\u200bলাদেশ\u200bের  রাজধানী  ঢাকা।  "
    result = normalize_bangla(raw)
    assert unicodedata.normalize("NFC", result) == result
    assert "\u200b" not in result
    assert "ঢাকা" in result


def test_normalize_preserves_danda():
    text = "এটি একটি বাক্য।"
    assert normalize_bangla(text).endswith("।")
