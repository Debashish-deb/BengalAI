"""Tests for banglaai_registry."""

from pathlib import Path

import pytest

from banglaai_core.paths import get_repo_root
from banglaai_registry.manifest import build_manifest, sha256_text, write_manifest
from banglaai_registry.schema import DocumentRecord
from banglaai_registry.sources import SourceValidationError, load_sources_csv, validate_sources

EXAMPLE_SOURCES = get_repo_root() / "data" / "manifests" / "sources.csv"


def test_load_example_sources():
    records = load_sources_csv(EXAMPLE_SOURCES)
    assert len(records) >= 6
    ids = {r.source_id for r in records}
    assert "wikipedia_bn_202311" in ids
    assert "sangraha_bn" in ids
    assert all(r.permission_evidence for r in records)


def test_validate_sources_passes():
    records = load_sources_csv(EXAMPLE_SOURCES)
    assert validate_sources(records) == []


def test_build_and_write_manifest(tmp_path):
    records = load_sources_csv(EXAMPLE_SOURCES)
    documents = [
        DocumentRecord(
            document_id="bnai_doc_00000001",
            source_id=records[0].source_id,
            language="bn",
            script_ratio_bengali=0.97,
            domain="education",
            license_status="approved",
            permission_evidence=records[0].permission_evidence,
            raw_sha256=sha256_text("test"),
            clean_sha256=sha256_text("test"),
        )
    ]
    manifest = build_manifest(
        sources=records,
        documents=documents,
        manifest_version="v001",
    )
    out = tmp_path / "manifest.jsonl"
    write_manifest(manifest, out)
    assert out.exists()
    assert out.read_text(encoding="utf-8").strip()


def test_rejects_missing_permission_for_approved(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "source_id,source_name,license_class,license_status,permission_evidence,language,domain,risk_rating\n"
        "s1,Test,CC BY,approved,,bn,general,low\n",
        encoding="utf-8",
    )
    with pytest.raises(SourceValidationError, match="permission_evidence"):
        load_sources_csv(bad_csv)
