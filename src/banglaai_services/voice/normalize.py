"""Bangla text normalization for display and speech."""

from __future__ import annotations

import re

_BANGLA = re.compile(r"[\u0980-\u09FF]")
_HTML_TAG = re.compile(r"<[^>]+>", re.MULTILINE)
_ZERO_WIDTH = re.compile(r"[\u200B-\u200D\uFEFF]")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_MULTI_SPACE = re.compile(r"[^\S\n\r]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_SENTENCE_BREAK = re.compile(r"(?<=[।.!?])\s+")
_URL = re.compile(r"https?:\/\/\S+|www\.\S+", re.IGNORECASE)
_EMAIL = re.compile(r"\b\S+@\S+\.\S+\b")
_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

_ENTITIES = {
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&#34;": '"',
    "&apos;": "'",
    "&#39;": "'",
    "&nbsp;": " ",
    "&#160;": " ",
    "&ndash;": "–",
    "&mdash;": "—",
    "&hellip;": "…",
    "&#8230;": "…",
}

_BUILTIN_ACRONYMS = {
    "AI": "এ আই",
    "WHO": "ডব্লিউ এইচ ও",
    "UN": "ইউ এন",
    "USA": "ইউ এস এ",
    "UK": "ইউ কে",
    "TV": "টিভি",
    "BCS": "বিসিএস",
    "SSC": "এসএসসি",
    "HSC": "এইচএসসি",
    "GDP": "জি ডি পি",
    "NASA": "নাসা",
    "UNESCO": "ইউনেস্কো",
    "IMF": "আইএমএফ",
    "FIFA": "ফিফা",
}

_PHONETIC_FIXES = {
    "মার্কিন": "মারকিন",
    "করেছে": "কোরেছে",
    "করেছেন": "কোরেছেন",
    "চলেছে": "চোলেছে",
    "গিয়েছে": "গিয়েছে",
    "গিয়েছেন": "গিয়েছেন",
    "সেকেতে": "সেকেন্ডে",
    "সেকতে": "সেকেন্ডে",
}

_NOISY_LINE = re.compile(
    r"^(share|follow us|advertisement|বিজ্ঞাপন|শেয়ার|শেয়ার|"
    r"আরও পড়ুন|আরও পড়ুন|comments?|related news|subscribe|newsletter|login|sign in)$",
    re.IGNORECASE,
)

_BOUNDARY = r"(?<![\w\u0980-\u09FF])"
_BOUNDARY_END = r"(?![\w\u0980-\u09FF])"


def decode_entities(text: str) -> str:
    for entity, replacement in _ENTITIES.items():
        text = text.replace(entity, replacement)
    text = re.sub(
        r"&#(\d+);",
        lambda match: chr(int(match.group(1))) if match.group(1).isdigit() else match.group(0),
        text,
    )
    text = re.sub(
        r"&#x([0-9a-fA-F]+);",
        lambda match: chr(int(match.group(1), 16)),
        text,
    )
    return text


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def remove_boilerplate_lines(text: str) -> str:
    lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            if lines and lines[-1]:
                lines.append("")
            continue
        if _NOISY_LINE.match(line):
            continue
        if len(line) <= 4 and not _BANGLA.search(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def normalize_for_display(text: str) -> str:
    if not text:
        return ""
    out = decode_entities(text)
    out = _HTML_TAG.sub(" ", out)
    out = _ZERO_WIDTH.sub("", out)
    out = _CONTROL_CHARS.sub(" ", out)
    out = re.sub(r"\s+([।.!?,;:])", r"\1", out)
    out = re.sub(r"([।.!?]){4,}", r"\1\1\1", out)
    out = remove_boilerplate_lines(out)
    return normalize_whitespace(out)


def is_bangla_like(text: str) -> bool:
    cleaned = normalize_for_display(text)
    if not cleaned:
        return False
    bangla_count = len(_BANGLA.findall(cleaned))
    if bangla_count >= 12:
        return True
    visible = re.sub(r"\s+", "", cleaned)
    if not visible:
        return False
    return bangla_count / len(visible) >= 0.08


def with_bangla_terminal(text: str) -> str:
    trimmed = normalize_for_display(text).rstrip()
    if not trimmed:
        return ""
    if re.search(r"[।.!?…]$", trimmed):
        return trimmed
    return f"{trimmed}।" if is_bangla_like(trimmed) else f"{trimmed}."


def number_to_bengali_words(number: int) -> str:
    if number < 0:
        return f"ঋণাত্মক {number_to_bengali_words(-number)}"
    if number == 0:
        return "শূন্য"

    units = ["", "এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়", "সাত", "আট", "নয়"]
    teens = [
        "দশ", "এগারো", "বারো", "তেরো", "চৌদ্দ", "পনেরো",
        "ষোলো", "সতেরো", "আঠারো", "উনিশ",
    ]
    tens = ["", "", "বিশ", "ত্রিশ", "চল্লিশ", "পঞ্চাশ", "ষাট", "সত্তর", "আশি", "নব্বই"]

    if number < 10:
        return units[number]
    if number < 20:
        return teens[number - 10]
    if number < 100:
        ten, rem = divmod(number, 10)
        prefix = tens[ten]
        return prefix if rem == 0 else f"{prefix} {units[rem]}"
    if number < 1000:
        hundred, rem = divmod(number, 100)
        prefix = "এক" if hundred == 1 else units[hundred]
        if rem == 0:
            return f"{prefix} শত"
        return f"{prefix} শত {number_to_bengali_words(rem)}"
    if number < 100000:
        thousand, rem = divmod(number, 1000)
        if rem == 0:
            return f"{number_to_bengali_words(thousand)} হাজার"
        return f"{number_to_bengali_words(thousand)} হাজার {number_to_bengali_words(rem)}"
    if number < 10000000:
        lakh, rem = divmod(number, 100000)
        if rem == 0:
            return f"{number_to_bengali_words(lakh)} লাখ"
        return f"{number_to_bengali_words(lakh)} লাখ {number_to_bengali_words(rem)}"

    crore, rem = divmod(number, 10000000)
    if rem == 0:
        return f"{number_to_bengali_words(crore)} কোটি"
    return f"{number_to_bengali_words(crore)} কোটি {number_to_bengali_words(rem)}"


def normalize_numbers(text: str) -> str:
    text = re.sub(
        r"[৳]\s*(\d{1,3}(?:,\d{2,3})+|\d+)",
        lambda match: f"{number_to_bengali_words(int(match.group(1).replace(',', '')))} টাকা",
        text,
    )
    text = re.sub(
        r"\b(\d{1,2}):(\d{2})(?:\s*ট[াায়ে]*)?",
        lambda match: (
            f"{number_to_bengali_words(int(match.group(1)))}টা"
            if match.group(2) == "00"
            else (
                f"{number_to_bengali_words(int(match.group(1)))}টা "
                f"{number_to_bengali_words(int(match.group(2)))} মিনিটে"
            )
        ),
        text,
    )
    text = re.sub(
        r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b",
        lambda match: (
            f"{number_to_bengali_words(int(match.group(1)))} "
            f"মাস {number_to_bengali_words(int(match.group(3)))}"
        ),
        text,
    )
    text = re.sub(
        r"\b\d{1,3}(?:,\d{2,3})+\b",
        lambda match: number_to_bengali_words(int(match.group(0).replace(",", ""))),
        text,
    )
    text = re.sub(
        r"\b(\d+)\b",
        lambda match: number_to_bengali_words(int(match.group(1))),
        text,
    )
    return text


def apply_builtin_acronyms(text: str, extra: dict[str, str] | None = None) -> str:
    acronyms = dict(_BUILTIN_ACRONYMS)
    if extra:
        acronyms.update(extra)
    out = text
    for acronym, spoken in acronyms.items():
        out = re.sub(
            rf"\b{re.escape(acronym)}\b",
            spoken,
            out,
            flags=re.IGNORECASE,
        )
    return out


def apply_phonetic_fixes(text: str, extra: dict[str, str] | None = None) -> str:
    fixes = dict(_PHONETIC_FIXES)
    if extra:
        fixes.update(extra)
    out = text
    for source, target in fixes.items():
        out = out.replace(source, target)
    return out


def apply_word_replacements(
    text: str,
    rules: dict[str, str],
    *,
    case_insensitive_latin: bool = False,
) -> tuple[str, list[dict[str, str]]]:
    """Replace whole words/phrases longest-first; returns applied overrides."""
    if not rules:
        return text, []

    applied: list[dict[str, str]] = []
    result = text
    for key in sorted(rules, key=len, reverse=True):
        value = rules[key]
        if not key or not value:
            continue
        flags = re.IGNORECASE if case_insensitive_latin and key.isascii() else 0
        pattern = re.compile(
            f"{_BOUNDARY}{re.escape(key)}{_BOUNDARY_END}",
            flags,
        )
        if not pattern.search(result):
            continue
        result = pattern.sub(value, result)
        applied.append({"surface": key, "pronunciation": value})
    return result, applied


def normalize_for_speech(
    text: str,
    *,
    language: str | None = None,
    glossary_acronyms: dict[str, str] | None = None,
) -> str:
    """Python port of droid BanglaTtsNormalizer.forSpeech() baseline."""
    out = normalize_for_display(text)
    if not out:
        return ""

    out = _URL.sub(" ", out)
    out = _EMAIL.sub(" ", out)
    out = _EMOJI.sub(" ", out)
    out = re.sub(r"[#*_`~|<>{}\[\]\\]", " ", out)
    out = out.translate(_BN_DIGITS)
    out = re.sub(
        r"([\u0980-\u09FF])\s*[-–—]\s*([\u0980-\u09FF])",
        r"\1 \2",
        out,
    )

    is_bangla = is_bangla_like(out) or (language or "").lower().startswith("bn")
    if is_bangla:
        out = out.replace("ডা.", "ডাক্তার").replace("ড.", "ডক্টর")
        out = apply_builtin_acronyms(out, glossary_acronyms)
        out = apply_phonetic_fixes(out)
        out = normalize_numbers(out)

    out = re.sub(r"\s*([।.!?])\s*", r"\1 ", out)
    out = re.sub(r"([,;])|(?<!\d):(?!\d)", r"\1 ", out)
    out = re.sub(r"([।.!?]){2,}", r"\1", out)
    out = normalize_whitespace(out)
    return with_bangla_terminal(out)


def split_sentences(text: str) -> list[str]:
    normalized = normalize_for_speech(text) if text.strip() else ""
    if not normalized:
        return []
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_BREAK.split(normalized)
        if sentence.strip()
    ]
    return sentences or [normalized]


def count_words(text: str) -> int:
    return len([part for part in re.split(r"\s+", text.strip()) if part])
