"""End-to-end document pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from banglaai_normalize.normalize import normalize_bangla
from banglaai_pipeline.dedup import DedupIndex
from banglaai_pipeline.langid import detect_language
from banglaai_pipeline.pii import contains_sensitive_content, detect_pii
from banglaai_pipeline.quality import quality_filter
from banglaai_registry.manifest import sha256_file, sha256_text


@dataclass
class PipelineResult:
    accepted: bool
    reason: str
    normalized_text: str
    raw_sha256: str
    clean_sha256: str
    language: str
    lang_confidence: float
    lang_bucket: str
    script_ratio: float
    pii_status: str
    duplicate_of: list[str]


def run_document_pipeline(
    *,
    document_id: str,
    text: str,
    raw_path: Path | None,
    dedup_index: DedupIndex | None = None,
    min_script_ratio: float = 0.7,
) -> PipelineResult:
    raw_sha = sha256_file(raw_path) if raw_path and raw_path.exists() else sha256_text(text)
    normalized = normalize_bangla(text)
    from banglaai_normalize.normalize import bengali_script_ratio

    script_ratio = bengali_script_ratio(normalized)

    lang = detect_language(normalized)
    if lang.language != "bn" and lang.bucket != "bn_banglish":
        return _reject(
            normalized, raw_sha, lang.language, lang.confidence, lang.bucket,
            script_ratio, "wrong_language", [],
        )

    quality = quality_filter(normalized, min_script_ratio=min_script_ratio)
    if not quality.accepted:
        return _reject(
            normalized, raw_sha, lang.language, lang.confidence, lang.bucket,
            script_ratio, quality.reason, [],
        )

    sensitive, sensitive_reason = contains_sensitive_content(normalized)
    if sensitive:
        return _reject(
            normalized, raw_sha, lang.language, lang.confidence, lang.bucket,
            script_ratio, sensitive_reason or "sensitive_content", [],
        )

    pii = detect_pii(normalized)
    pii_status = "none_detected" if not pii.detected else f"detected:{','.join(pii.categories)}"
    clean_text = pii.redacted_text if pii.detected else normalized

    duplicates: list[str] = []
    if dedup_index is not None:
        ok, dedup_reason, dup_ids = dedup_index.check(document_id, clean_text)
        if not ok:
            return _reject(
                clean_text, raw_sha, lang.language, lang.confidence, lang.bucket,
                script_ratio, dedup_reason or "duplicate", dup_ids,
            )
        duplicates = dup_ids

    return PipelineResult(
        accepted=True,
        reason="accepted",
        normalized_text=clean_text,
        raw_sha256=raw_sha,
        clean_sha256=sha256_text(clean_text),
        language=lang.language,
        lang_confidence=lang.confidence,
        lang_bucket=lang.bucket,
        script_ratio=script_ratio,
        pii_status=pii_status,
        duplicate_of=duplicates,
    )


def _reject(
    text: str,
    raw_sha: str,
    language: str,
    confidence: float,
    bucket: str,
    script_ratio: float,
    reason: str,
    duplicate_of: list[str],
) -> PipelineResult:
    return PipelineResult(
        accepted=False,
        reason=reason,
        normalized_text=text,
        raw_sha256=raw_sha,
        clean_sha256=sha256_text(text),
        language=language,
        lang_confidence=confidence,
        lang_bucket=bucket,
        script_ratio=script_ratio,
        pii_status="not_checked",
        duplicate_of=duplicate_of,
    )
