"""Raw file ingestion — master plan Page 12."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from banglaai_core.config import load_project_config, storage_path
from banglaai_core.paths import resolve_path
from banglaai_pipeline.dedup import DedupIndex
from banglaai_pipeline.pipeline import run_document_pipeline
from banglaai_registry.manifest import build_manifest, sha256_file, write_manifest
from banglaai_registry.schema import DocumentRecord
from banglaai_registry.sources import load_sources_csv, validate_sources


def ingest_raw_file(
    *,
    raw_path: Path,
    source_id: str,
    document_id: str,
    domain: str,
    license_status: str,
    permission_evidence: str,
    register_label: str = "bn_formal",
    dedup_index: DedupIndex | None = None,
) -> tuple[DocumentRecord | None, str]:
    text = raw_path.read_text(encoding="utf-8")
    result = run_document_pipeline(
        document_id=document_id,
        text=text,
        raw_path=raw_path,
        dedup_index=dedup_index,
    )
    if not result.accepted:
        _quarantine(raw_path, result.reason, source_id)
        return None, result.reason

    staging_path = storage_path("staging_root") / f"{document_id}.txt"
    staging_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.write_text(result.normalized_text, encoding="utf-8")

    record = DocumentRecord(
        document_id=document_id,
        source_id=source_id,
        language=result.language,
        script_ratio_bengali=result.script_ratio,
        domain=domain,
        license_status=license_status,
        permission_evidence=permission_evidence,
        raw_sha256=result.raw_sha256,
        clean_sha256=result.clean_sha256,
        pii_status=result.pii_status,
        register_label=register_label,
        detected_lang=result.language,
        lang_confidence=result.lang_confidence,
        lang_bucket=result.lang_bucket,
        dedup_winner_id=document_id if not result.duplicate_of else result.duplicate_of[0],
        duplicate_ids=result.duplicate_of,
    )
    return record, result.reason


def ingest_raw_directory(
    *,
    raw_dir: Path,
    sources_csv: Path,
    manifest_version: str,
    output_manifest: Path,
) -> dict:
    sources = load_sources_csv(sources_csv)
    errors = validate_sources(sources)
    if errors:
        raise ValueError("Source validation failed: " + "; ".join(errors))

    source_map = {s.source_id: s for s in sources}
    dedup = DedupIndex()
    documents: list[DocumentRecord] = []
    rejected_rows: list[dict] = []

    raw_files = _iter_raw_files(raw_dir)
    for idx, raw_path in enumerate(raw_files):
        source_id = _infer_source_id(raw_path, source_map, raw_dir)
        if source_id is None:
            continue
        source = source_map[source_id]
        doc_id = f"bnai_doc_{idx:08d}"
        record, reason = ingest_raw_file(
            raw_path=raw_path,
            source_id=source_id,
            document_id=doc_id,
            domain=source.domain,
            license_status=source.license_status,
            permission_evidence=source.permission_evidence,
        )
        if record:
            documents.append(record)
        else:
            rejected_rows.append(
                {
                    "document_id": doc_id,
                    "source_id": source_id,
                    "raw_path": str(raw_path),
                    "reason": reason,
                    "raw_sha256": sha256_file(raw_path),
                }
            )

    _write_rejection_audit(rejected_rows)
    manifest = build_manifest(sources=sources, documents=documents, manifest_version=manifest_version)
    staging_root = storage_path("staging_root")
    staging_texts = [
        path.read_text(encoding="utf-8")
        for path in sorted(staging_root.glob("*.txt"))
        if path.is_file()
    ]
    if staging_texts:
        from banglaai_tokenizer.fertility import estimate_fertility

        fertility = estimate_fertility(staging_texts)
        manifest["corpus_stats"] = {
            "total_chars": fertility.total_chars,
            "estimated_tokens": fertility.estimated_tokens,
            "fertility": fertility.fertility,
            "sample_count": fertility.sample_count,
            "note": "build-phase pilot corpus; production CPT requires target token budget per master plan",
        }
    write_manifest(manifest, output_manifest)
    return manifest


def _iter_raw_files(raw_dir: Path) -> list[Path]:
    """Collect .txt raw files from flat layout and data/raw/<source_id>/ subdirs."""
    return sorted(p for p in raw_dir.rglob("*.txt") if p.is_file())


def _infer_source_id(raw_path: Path, source_map: dict, raw_dir: Path) -> str | None:
    try:
        rel = raw_path.relative_to(raw_dir)
        if len(rel.parts) > 1:
            parent = rel.parts[0]
            if parent in source_map:
                return parent
    except ValueError:
        pass

    stem = raw_path.stem
    matches = [sid for sid in source_map if stem.startswith(sid) or stem == sid]
    if matches:
        return max(matches, key=len)
    prefix = raw_path.name.split("_")[0]
    for source_id in source_map:
        if source_id.endswith(prefix) or prefix in source_id:
            return source_id
    return None


def _quarantine(raw_path: Path, reason: str, source_id: str) -> None:
    rejected_root = storage_path("rejected_root")
    target = rejected_root / f"{raw_path.stem}__{reason}{raw_path.suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(raw_path.read_text(encoding="utf-8"), encoding="utf-8")
    audit = resolve_path("data/audits/rejection_log.csv")
    audit.parent.mkdir(parents=True, exist_ok=True)
    write_header = not audit.exists()
    with audit.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["timestamp", "source_id", "raw_path", "reason"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source_id": source_id,
                "raw_path": str(raw_path),
                "reason": reason,
            }
        )


def _write_rejection_audit(rows: list[dict]) -> None:
    if not rows:
        return
    audit = resolve_path("data/audits/rejection_log.csv")
    audit.parent.mkdir(parents=True, exist_ok=True)
    write_header = not audit.exists()
    with audit.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
