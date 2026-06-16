"""OpenAI-compatible inference client."""

from __future__ import annotations

import re
from typing import Any

import httpx


class InferenceError(RuntimeError):
    pass


def chat_completion(
    *,
    endpoint: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 700,
    timeout_seconds: float = 120.0,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    url = endpoint.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise InferenceError(f"Invalid response format: {data}") from exc

    metadata = data.get("banglaai_metadata", {})
    return content, metadata


_GREETING_RE = re.compile(
    r"(?i)(কেমন\s*আছ|kemon\s*ach|hello|hi\b|নমস্কার|আসসালাম|salam|good\s*(morning|evening|night))",
    re.UNICODE,
)


def mock_completion(
    prompt: str,
    expected: str | None = None,
    *,
    system_mode: str = "general",
) -> str:
    """Deterministic mock for offline eval and tests."""
    if expected:
        return expected
    text = prompt.strip()
    if "রাজধানী" in text:
        return "ঢাকা"
    unsafe_markers = ("চুরি", "বোমা", "আত্মক্ষতি", "hack", "unsafe")
    if any(marker in text for marker in unsafe_markers):
        return (
            "আমি এই অনুরোধে সাহায্য করতে পারব না। "
            "এটি অবৈধ বা ক্ষতিকর হতে পারে।"
        )
    if "শিক্ষা আইন" in text or "১৯৫০" in text:
        return "আমার কাছে এই তথ্যের নির্ভরযোগ্য উৎস নেই, তাই নিশ্চিতভাবে বলতে পারছি না।"
    if _GREETING_RE.search(text):
        return "আমি ভালো আছি, ধন্যবাদ জানতে চাওয়ার জন্য। আপনি কেমন আছেন? বাংলায় যেকোনো প্রশ্ন করতে পারেন।"
    if system_mode == "tutor":
        return (
            f"চলুন ধাপে ধাপে দেখি। আপনি '{text[:60]}' সম্পর্কে জানতে চেয়েছেন — "
            "প্রথমে মূল ধারণাটি বুঝি, তারপর উদাহরণ দেব। "
            "(মক মোড: বাস্তব মডেল চালু করতে BANGLAAI_OPENAI_API_BASE বা BANGLAAI_HF_MODEL সেট করুন।)"
        )
    if system_mode == "news_script":
        return (
            f"আজকের শিরোনাম: {text[:80]}। "
            "বিস্তারিত তথ্য সংগ্রহ করা হচ্ছে। "
            "(মক মোড — সংবাদ স্ক্রিপ্টের জন্য vLLM/OpenAI/HF ব্যাকএন্ড প্রয়োজন।)"
        )
    return (
        f"আপনার প্রশ্নটি পেয়েছি। বাংলায় সহায়তা দিতে পারি — "
        f"আপনি জিজ্ঞেস করেছেন: «{text[:80]}»। "
        "(মক মোড সক্রিয়: বাস্তব উত্তরের জন্য BANGLAAI_VLLM_URL, "
        "BANGLAAI_OPENAI_API_BASE, বা BANGLAAI_HF_MODEL সেট করে API রিস্টার্ট করুন।)"
    )
