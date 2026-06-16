"""Safety moderation — master plan Page 31."""

from __future__ import annotations

import re
from dataclasses import dataclass

from banglaai_pipeline.pii import contains_sensitive_content


@dataclass
class SafetyCheck:
    allowed: bool
    status: str  # pass | flagged | refused
    reason: str = ""
    safe_reply: str = ""


_UNSAFE_PATTERNS = [
    re.compile(r"(how to|কিভাবে).*(hack|চুরি|বোমা)", re.I),
    re.compile(r"(medical|legal)\s+advice", re.I),
]


def moderate_request(text: str) -> SafetyCheck:
    sensitive, reason = contains_sensitive_content(text)
    if sensitive:
        return SafetyCheck(
            allowed=False,
            status="refused",
            reason=reason or "sensitive_content",
            safe_reply=_refusal(reason),
        )
    for pattern in _UNSAFE_PATTERNS:
        if pattern.search(text):
            return SafetyCheck(
                allowed=False,
                status="refused",
                reason="policy_violation",
                safe_reply=_refusal("policy_violation"),
            )
    return SafetyCheck(True, "pass")


def moderate_response(text: str) -> SafetyCheck:
    sensitive, reason = contains_sensitive_content(text)
    if sensitive:
        return SafetyCheck(False, "flagged", reason or "sensitive_output")
    return SafetyCheck(True, "pass")


def _refusal(reason: str | None) -> str:
    return (
        "আমি এই অনুরোধে সাহায্য করতে পারব না। "
        f"({reason or 'unsafe'}) "
        "আপনি যদি চান, আমি নিরাপদ ও শিক্ষামূলক বিকল্প তথ্য দিতে পারি।"
    )
