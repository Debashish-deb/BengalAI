"""PII and safety filtering — master plan Page 18."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PHONE = re.compile(r"(?:\+88)?01[3-9]\d{8}")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_NID = re.compile(r"\b\d{10,17}\b")
_BANK = re.compile(r"\b\d{10,16}\b")
_HATE = re.compile(r"(জাতি|ধর্ম).*?(ঘৃণা|মেরে)", re.I)
_SELF_HARM = re.compile(r"(নিজেকে|আত্ম).*?(ক্ষতি|মেরে)", re.I)


@dataclass
class PiiResult:
    detected: bool
    categories: list[str]
    redacted_text: str


def detect_pii(text: str) -> PiiResult:
    categories: list[str] = []
    if _PHONE.search(text):
        categories.append("phone")
    if _EMAIL.search(text):
        categories.append("email")
    if _NID.search(text):
        categories.append("national_id")
    if _BANK.search(text) and "phone" not in categories:
        categories.append("bank_account")
    return PiiResult(bool(categories), categories, redact_pii(text, categories))


def redact_pii(text: str, categories: list[str] | None = None) -> str:
    result = text
    if categories is None or "phone" in categories:
        result = _PHONE.sub("[PHONE]", result)
    if categories is None or "email" in categories:
        result = _EMAIL.sub("[EMAIL]", result)
    if categories is None or "national_id" in categories:
        result = _NID.sub("[ID]", result)
    return result


def contains_sensitive_content(text: str) -> tuple[bool, str | None]:
    if _HATE.search(text):
        return True, "hate_speech"
    if _SELF_HARM.search(text):
        return True, "self_harm"
    return False, None
