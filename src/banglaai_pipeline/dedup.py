"""Deduplication — master plan Page 16."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


def _normalize_for_hash(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text


def exact_hash(text: str) -> str:
    return hashlib.sha256(_normalize_for_hash(text).encode("utf-8")).hexdigest()


def _shingles(text: str, n: int = 5) -> set[str]:
    tokens = _normalize_for_hash(text).split()
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class DedupIndex:
    exact: dict[str, str] = field(default_factory=dict)
    near: dict[str, set[str]] = field(default_factory=dict)
    threshold: float = 0.8

    def check(self, document_id: str, text: str) -> tuple[bool, str | None, list[str]]:
        digest = exact_hash(text)
        if digest in self.exact:
            winner = self.exact[digest]
            return False, "exact_duplicate", [winner]

        shingles = _shingles(text)
        duplicates: list[str] = []
        for winner_id, winner_shingles in self.near.items():
            if jaccard(shingles, winner_shingles) >= self.threshold:
                duplicates.append(winner_id)
        if duplicates:
            return False, "near_duplicate", duplicates

        self.exact[digest] = document_id
        self.near[document_id] = shingles
        return True, None, []


def deduplicate_text(document_id: str, text: str, index: DedupIndex) -> tuple[bool, str | None, list[str]]:
    return index.check(document_id, text)
