"""Sentence-aware chunking aligned with droid chunking policy v2."""

from __future__ import annotations

from typing import Any

from banglaai_services.voice.assets import TtsKnowledgeBundle
from banglaai_services.voice.fluency import connector_tokens
from banglaai_services.voice.normalize import (
    _SENTENCE_BREAK,
    count_words,
    normalize_for_speech,
    with_bangla_terminal,
)


def chunking_limits(bundle: TtsKnowledgeBundle) -> tuple[int, int, int]:
    policy = bundle.chunking_policy.get("chunkChars", {})
    target = int(policy.get("target", 90))
    hard_max = int(policy.get("hardMax", 260))
    merge_threshold = max(20, int(target * 0.25))
    return target, hard_max, merge_threshold


def split_long_text(text: str, hard_max_chars: int, connectors: tuple[str, ...]) -> list[str]:
    parts: list[str] = []
    remaining = text.strip()

    while len(remaining) > hard_max_chars:
        split_at = max(
            remaining.rfind(",", 0, hard_max_chars),
            remaining.rfind(";", 0, hard_max_chars),
            remaining.rfind(":", 0, hard_max_chars),
        )
        for connector in connectors:
            idx = remaining.rfind(connector.strip(), 0, hard_max_chars)
            if idx > split_at:
                split_at = idx

        if split_at < int(hard_max_chars * 0.45):
            split_at = remaining.rfind(" ", 0, hard_max_chars)
        if split_at < int(hard_max_chars * 0.45):
            split_at = hard_max_chars

        parts.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()

    if remaining:
        parts.append(remaining)
    return parts


def chunk_text_for_speech(
    text: str,
    *,
    bundle: TtsKnowledgeBundle,
    max_chars: int | None = None,
    hard_max_chars: int | None = None,
    language: str | None = None,
    glossary_acronyms: dict[str, str] | None = None,
    already_normalized: bool = False,
) -> list[str]:
    target_chars, policy_hard, merge_threshold = chunking_limits(bundle)
    target = max_chars or target_chars
    hard_limit = hard_max_chars or policy_hard
    connectors = connector_tokens(bundle)

    if already_normalized:
        normalized = text.strip()
    else:
        normalized = normalize_for_speech(
            text,
            language=language,
            glossary_acronyms=glossary_acronyms,
        )
    if not normalized:
        return []

    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_BREAK.split(normalized)
        if sentence.strip()
    ]
    if not sentences:
        sentences = [normalized]
    chunks: list[str] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        value = with_bangla_terminal(buffer)
        if value:
            chunks.append(value)
        buffer = ""

    for sentence in sentences:
        if len(sentence) > hard_limit:
            flush()
            for part in split_long_text(sentence, hard_limit, connectors):
                chunks.append(with_bangla_terminal(part))
            continue

        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if buffer and len(candidate) > target:
            flush()
            buffer = sentence
        else:
            buffer = candidate

    flush()
    merged = _merge_small_chunks(chunks, merge_threshold)
    return [chunk for chunk in merged if len(chunk) >= 2]


def _merge_small_chunks(chunks: list[str], merge_threshold: int) -> list[str]:
    if len(chunks) <= 1:
        return chunks

    result: list[str] = []
    buf = ""

    for index, chunk in enumerate(chunks):
        if len(chunk) < merge_threshold and index < len(chunks) - 1:
            buf = f"{buf} {chunk}".strip() if buf else chunk
            continue
        if buf:
            result.append(f"{buf} {chunk}".strip())
            buf = ""
        else:
            result.append(chunk)

    if buf:
        result.append(buf)
    return result


def chunk_policy_metadata(bundle: TtsKnowledgeBundle) -> dict[str, Any]:
    target, hard_max, merge_threshold = chunking_limits(bundle)
    return {
        "config_version": bundle.chunking_policy.get("configVersion"),
        "chunk_chars": bundle.chunking_policy.get("chunkChars"),
        "split_priority": bundle.chunking_policy.get("splitPriority"),
        "resolved_target_chars": target,
        "resolved_hard_max_chars": hard_max,
        "merge_threshold": merge_threshold,
    }
