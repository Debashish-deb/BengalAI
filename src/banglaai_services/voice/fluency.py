"""Fluency and pause profiling from droid JSON assets."""

from __future__ import annotations

import re
from typing import Any

from banglaai_services.voice.assets import TtsKnowledgeBundle

_CONNECTOR_SPLIT = (
    " কিন্তু ",
    " তবে ",
    " কারণ ",
    " যদিও ",
    " এবং ",
    " অথবা ",
    " এদিকে ",
    " অন্যদিকে ",
    " তাই ",
    " সুতরাং ",
    " এছাড়াও ",
    " ফলে ",
    " বলে ",
    " যখন ",
    " যেখানে ",
    " আর ",
)


def connector_tokens(bundle: TtsKnowledgeBundle) -> tuple[str, ...]:
    fluency = bundle.fluency_rules.get("connectorPauseRules", {})
    if isinstance(fluency, dict) and fluency:
        return tuple(f" {token.strip()} " for token in fluency if token.strip())
    return _CONNECTOR_SPLIT


def punctuation_pause_ms(bundle: TtsKnowledgeBundle, char: str) -> int | None:
    fluency = bundle.fluency_rules.get("punctuationPauseRules", {})
    if isinstance(fluency, dict):
        rule = fluency.get(char)
        if isinstance(rule, dict) and "pauseAfterMs" in rule:
            return int(rule["pauseAfterMs"])

    baseline = bundle.pause_profile.get("baseline", {})
    if char == "।" and isinstance(baseline, dict):
        return int(baseline.get("sentenceEndMs", 300))
    if char == "," and isinstance(baseline, dict):
        return int(baseline.get("commaMs", 130))
    return None


def chunk_pause_ms_after(text: str, bundle: TtsKnowledgeBundle) -> int:
    stripped = text.rstrip()
    if not stripped:
        return int(bundle.pause_profile.get("baseline", {}).get("phraseBoundaryMs", 120))

    last = stripped[-1]
    pause = punctuation_pause_ms(bundle, last)
    if pause is not None:
        return pause

    for token in connector_tokens(bundle):
        bare = token.strip()
        if stripped.endswith(bare):
            rules = bundle.fluency_rules.get("connectorPauseRules", {})
            if isinstance(rules, dict) and bare in rules:
                rule = rules[bare]
                if isinstance(rule, dict) and "pauseAfterMs" in rule:
                    return int(rule["pauseAfterMs"])

    baseline = bundle.pause_profile.get("baseline", {})
    if isinstance(baseline, dict):
        return int(baseline.get("phraseBoundaryMs", 120))
    return 120


def analyze_chunk_fluency(text: str, bundle: TtsKnowledgeBundle) -> dict[str, Any]:
    connector_rules = bundle.fluency_rules.get("connectorPauseRules", {})
    hits: list[dict[str, Any]] = []
    if isinstance(connector_rules, dict):
        for token, rule in connector_rules.items():
            if token and token in text and isinstance(rule, dict):
                hits.append(
                    {
                        "connector": token,
                        "pause_before_ms": rule.get("pauseBeforeMs"),
                        "pause_after_ms": rule.get("pauseAfterMs"),
                        "strength": rule.get("strength"),
                    }
                )

    return {
        "target_style": bundle.fluency_rules.get("targetStyle"),
        "pause_ms_after": chunk_pause_ms_after(text, bundle),
        "minor_pause_count": len(re.findall(r"[,;:]", text)),
        "major_pause_count": len(re.findall(r"[.!?।…]", text)),
        "connector_hits": hits,
    }


def fluency_constraints_for_prompt(bundle: TtsKnowledgeBundle) -> str:
    sentence = bundle.fluency_rules.get("sentenceLength", {})
    chunk_words = bundle.fluency_rules.get("recommendedChunkWords", {})
    chunk_chars = bundle.chunking_policy.get("chunkChars", {})
    style = bundle.fluency_rules.get("targetStyle", "news_anchor")

    median = sentence.get("medianWords", 7)
    target_words = chunk_words.get("target", 9)
    target_chars = chunk_chars.get("target", 90)

    return (
        f"TTS fluency ({style}): prefer ~{median} words per sentence, "
        f"chunk target ~{target_words} words / ~{target_chars} chars, "
        "clear danda (।) endings, short broadcast sentences."
    )
