"""Source CSV ingestion and validation."""

from __future__ import annotations

import csv
from pathlib import Path

from banglaai_registry.schema import ALLOWED_LICENSE_STATUSES, REQUIRED_SOURCE_FIELDS, SourceRecord


class SourceValidationError(ValueError):
    """Raised when source metadata fails validation."""


def load_sources_csv(path: Path) -> list[SourceRecord]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SourceValidationError("CSV has no header row")
        records = []
        for row_num, row in enumerate(reader, start=2):
            records.append(_row_to_record(row, row_num))
        return records


def validate_sources(records: list[SourceRecord]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    for record in records:
        if record.source_id in seen_ids:
            errors.append(f"Duplicate source_id: {record.source_id}")
        seen_ids.add(record.source_id)
        if record.license_status not in ALLOWED_LICENSE_STATUSES:
            errors.append(
                f"{record.source_id}: invalid license_status '{record.license_status}'"
            )
        if record.license_status == "approved" and not record.permission_evidence.strip():
            errors.append(f"{record.source_id}: approved sources require permission_evidence")
    return errors


def _row_to_record(row: dict[str, str], row_num: int) -> SourceRecord:
    missing = [field for field in REQUIRED_SOURCE_FIELDS if not row.get(field, "").strip()]
    if missing:
        raise SourceValidationError(
            f"Row {row_num} missing required fields: {', '.join(missing)}"
        )
    return SourceRecord(
        source_id=row["source_id"].strip(),
        source_name=row["source_name"].strip(),
        license_class=row["license_class"].strip(),
        license_status=row["license_status"].strip(),
        permission_evidence=row["permission_evidence"].strip(),
        language=row["language"].strip(),
        domain=row["domain"].strip(),
        risk_rating=row["risk_rating"].strip(),
        url=row.get("url", "").strip(),
        owner=row.get("owner", "").strip(),
        expected_size_mb=row.get("expected_size_mb", "").strip(),
        notes=row.get("notes", "").strip(),
    )
