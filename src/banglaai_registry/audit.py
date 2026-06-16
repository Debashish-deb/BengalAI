"""License audit tooling — master plan Pages 9–10."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from banglaai_core.paths import get_repo_root, resolve_path
from banglaai_registry.schema import ALLOWED_LICENSE_STATUSES
from banglaai_registry.sources import SourceValidationError, load_sources_csv, validate_sources

AUDIT_VERSION = "v001"
AUDIT_FIELDS = (
    "source_id",
    "source_name",
    "license_class",
    "license_status",
    "risk_rating",
    "evidence_status",
    "allowed_training_use",
    "recommended_tier",
    "attribution_required",
    "notes",
)

ALLOWED_TIERS = {"raw", "staging", "curated", "rejected"}


@dataclass
class LicenseAuditRow:
    source_id: str
    source_name: str
    license_class: str
    license_status: str
    risk_rating: str
    evidence_status: str
    allowed_training_use: str
    recommended_tier: str
    attribution_required: str
    notes: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "source_name": self.source_name,
            "license_class": self.license_class,
            "license_status": self.license_status,
            "risk_rating": self.risk_rating,
            "evidence_status": self.evidence_status,
            "allowed_training_use": self.allowed_training_use,
            "recommended_tier": self.recommended_tier,
            "attribution_required": self.attribution_required,
            "notes": self.notes,
        }


def _evidence_status(permission_evidence: str, *, repo_root: Path) -> str:
    evidence = permission_evidence.strip()
    if not evidence:
        return "missing"
    evidence_path = resolve_path(evidence, base=repo_root)
    if evidence_path.is_file():
        return "present"
    return "missing"


def _allowed_training_use(license_status: str, evidence_status: str) -> str:
    if license_status == "approved":
        return "yes" if evidence_status == "present" else "conditional"
    if license_status == "conditional":
        return "conditional"
    if license_status == "rejected":
        return "no"
    if license_status == "pending":
        return "conditional"
    return "no"


def _recommended_tier(license_status: str, evidence_status: str) -> str:
    if license_status == "rejected":
        return "rejected"
    if license_status == "pending":
        return "raw"
    if license_status == "conditional":
        return "staging"
    if license_status == "approved" and evidence_status == "present":
        return "curated"
    return "staging"


def _attribution_required(license_class: str) -> str:
    lowered = license_class.lower()
    if "cc by" in lowered or "creative commons" in lowered:
        return "yes"
    if "public domain" in lowered or "cc0" in lowered:
        return "no"
    return "review_required"


def audit_source(record, *, repo_root: Path | None = None) -> LicenseAuditRow:
    root = repo_root or get_repo_root()
    evidence_status = _evidence_status(record.permission_evidence, repo_root=root)
    return LicenseAuditRow(
        source_id=record.source_id,
        source_name=record.source_name,
        license_class=record.license_class,
        license_status=record.license_status,
        risk_rating=record.risk_rating,
        evidence_status=evidence_status,
        allowed_training_use=_allowed_training_use(record.license_status, evidence_status),
        recommended_tier=_recommended_tier(record.license_status, evidence_status),
        attribution_required=_attribution_required(record.license_class),
        notes=record.notes,
    )


def run_license_audit(
    sources_csv: Path,
    *,
    output_path: Path | None = None,
    audit_version: str = AUDIT_VERSION,
) -> Path:
    """Audit all sources and write license_audit CSV."""
    sources_path = resolve_path(sources_csv)
    records = load_sources_csv(sources_path)
    validation_errors = validate_sources(records)
    if validation_errors:
        raise SourceValidationError("; ".join(validation_errors))

    repo_root = get_repo_root()
    rows = [audit_source(record, repo_root=repo_root) for record in records]

    if output_path is None:
        output_path = repo_root / "data" / "audits" / f"license_audit_{audit_version}.csv"
    else:
        output_path = resolve_path(output_path)

    write_license_audit(rows, output_path)
    return output_path


def write_license_audit(rows: list[LicenseAuditRow], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(AUDIT_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())
    return output_path
