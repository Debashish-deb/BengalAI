"""Tests for license audit tooling."""

from pathlib import Path

import pytest

from banglaai_core.paths import get_repo_root
from banglaai_registry.audit import audit_source, run_license_audit, write_license_audit
from banglaai_registry.schema import SourceRecord
from banglaai_registry.sources import load_sources_csv

EXAMPLE_SOURCES = get_repo_root() / "data" / "manifests" / "sources.csv"


def test_audit_source_maps_fields():
    record = SourceRecord(
        source_id="s1",
        source_name="Test Source",
        license_class="CC BY 4.0",
        license_status="approved",
        permission_evidence="contracts/example_001.pdf",
        language="bn",
        domain="education",
        risk_rating="low",
    )
    row = audit_source(record, repo_root=get_repo_root())
    assert row.license_class == "CC BY 4.0"
    assert row.risk_rating == "low"
    assert row.evidence_status in {"present", "missing"}
    assert row.allowed_training_use in {"yes", "conditional"}
    assert row.recommended_tier in {"raw", "staging", "curated", "rejected"}


def test_run_license_audit_writes_csv(tmp_path):
    evidence = tmp_path / "contracts" / "test.pdf"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("permission proof", encoding="utf-8")

    sources = tmp_path / "sources.csv"
    sources.write_text(
        "source_id,source_name,license_class,license_status,permission_evidence,language,domain,risk_rating\n"
        f"s1,Example,CC BY 4.0,approved,{evidence},bn,education,low\n",
        encoding="utf-8",
    )

    output = tmp_path / "audit.csv"
    result = run_license_audit(sources, output_path=output)
    assert result == output
    text = output.read_text(encoding="utf-8")
    assert "source_id" in text
    assert "s1" in text
    assert "present" in text
    assert "curated" in text


def test_audit_flags_missing_evidence(tmp_path):
    record = SourceRecord(
        source_id="s2",
        source_name="No Evidence",
        license_class="CC BY 4.0",
        license_status="approved",
        permission_evidence="contracts/missing.pdf",
        language="bn",
        domain="general",
        risk_rating="medium",
    )
    row = audit_source(record, repo_root=tmp_path)
    assert row.evidence_status == "missing"
    assert row.allowed_training_use == "conditional"
    assert row.recommended_tier == "staging"


def test_rejected_source_tier():
    record = SourceRecord(
        source_id="s3",
        source_name="Rejected",
        license_class="Copyright",
        license_status="rejected",
        permission_evidence="contracts/none.pdf",
        language="bn",
        domain="news",
        risk_rating="critical",
    )
    row = audit_source(record, repo_root=get_repo_root())
    assert row.allowed_training_use == "no"
    assert row.recommended_tier == "rejected"


def test_example_sources_audit_runs():
    records = load_sources_csv(EXAMPLE_SOURCES)
    rows = [audit_source(r, repo_root=get_repo_root()) for r in records]
    assert len(rows) >= 1
    out = get_repo_root() / "data" / "audits" / "license_audit_test.csv"
    write_license_audit(rows, out)
    assert out.exists()
