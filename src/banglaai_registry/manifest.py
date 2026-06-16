"""Manifest building and versioned JSONL output."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from banglaai_registry.schema import DocumentRecord, SourceRecord


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(
    *,
    sources: list[SourceRecord],
    documents: list[DocumentRecord],
    manifest_version: str,
) -> dict:
    approved = [doc for doc in documents if doc.license_status == "approved"]
    return {
        "manifest_version": manifest_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_count": len(sources),
        "document_count": len(documents),
        "approved_document_count": len(approved),
        "sources": [source.to_dict() for source in sources],
        "documents": [doc.to_dict() for doc in documents],
    }


def write_manifest(manifest: dict, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for doc in manifest["documents"]:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
    meta_path = output_path.with_suffix(".meta.json")
    meta = {key: value for key, value in manifest.items() if key != "documents"}
    meta["manifest_sha256"] = sha256_file(output_path)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
