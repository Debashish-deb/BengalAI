"""SFT and preference JSONL validation — master plan Pages 20–21."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from banglaai_core.paths import resolve_path
from banglaai_registry.schema import REGISTER_LABELS

SFT_REQUIRED_FIELDS = ("instruction", "response", "task_type", "register_label")
PREF_REQUIRED_FIELDS = ("prompt", "chosen", "rejected", "register_label")

SFT_TASK_TYPES = frozenset(
    {
        "qa",
        "summarization",
        "translation",
        "writing",
        "grammar",
        "math",
        "coding",
        "classification",
        "rewriting",
        "dialog",
        "safety_refusal",
        "tutoring",
    }
)


class DatasetValidationError(ValueError):
    """Raised when SFT or preference JSONL fails validation."""


@dataclass
class ValidationReport:
    path: str
    record_count: int
    task_types: set[str] = field(default_factory=set)
    register_labels: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _load_jsonl(path: Path) -> list[tuple[int, dict]]:
    records: list[tuple[int, dict]] = []
    with path.open(encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"{path}:{line_num}: invalid JSON — {exc.msg}"
                ) from exc
            if not isinstance(payload, dict):
                raise DatasetValidationError(
                    f"{path}:{line_num}: expected JSON object, got {type(payload).__name__}"
                )
            records.append((line_num, payload))
    return records


def _missing_fields(record: dict, required: tuple[str, ...]) -> list[str]:
    return [name for name in required if not str(record.get(name, "")).strip()]


def validate_sft_jsonl(path: Path | str) -> ValidationReport:
    """Validate an instruction-tuning JSONL file."""
    resolved = resolve_path(path)
    report = ValidationReport(path=str(resolved), record_count=0)

    if not resolved.is_file():
        report.errors.append(f"file not found: {resolved}")
        return report

    records = _load_jsonl(resolved)
    report.record_count = len(records)
    if not records:
        report.errors.append("file is empty")
        return report

    for line_num, record in records:
        missing = _missing_fields(record, SFT_REQUIRED_FIELDS)
        if missing:
            report.errors.append(
                f"line {line_num}: missing required fields: {', '.join(missing)}"
            )
            continue

        task_type = str(record["task_type"]).strip()
        register_label = str(record["register_label"]).strip()
        report.task_types.add(task_type)
        report.register_labels.add(register_label)

        if task_type not in SFT_TASK_TYPES:
            report.errors.append(
                f"line {line_num}: unknown task_type '{task_type}' "
                f"(expected one of {sorted(SFT_TASK_TYPES)})"
            )
        if register_label not in REGISTER_LABELS:
            report.errors.append(
                f"line {line_num}: unknown register_label '{register_label}' "
                f"(expected one of {sorted(REGISTER_LABELS)})"
            )

    return report


def validate_preference_jsonl(path: Path | str) -> ValidationReport:
    """Validate a preference-tuning JSONL file (chosen/rejected pairs)."""
    resolved = resolve_path(path)
    report = ValidationReport(path=str(resolved), record_count=0)

    if not resolved.is_file():
        report.errors.append(f"file not found: {resolved}")
        return report

    records = _load_jsonl(resolved)
    report.record_count = len(records)
    if not records:
        report.errors.append("file is empty")
        return report

    for line_num, record in records:
        missing = _missing_fields(record, PREF_REQUIRED_FIELDS)
        if missing:
            report.errors.append(
                f"line {line_num}: missing required fields: {', '.join(missing)}"
            )
            continue

        register_label = str(record["register_label"]).strip()
        report.register_labels.add(register_label)

        if register_label not in REGISTER_LABELS:
            report.errors.append(
                f"line {line_num}: unknown register_label '{register_label}' "
                f"(expected one of {sorted(REGISTER_LABELS)})"
            )

        chosen = str(record["chosen"]).strip()
        rejected = str(record["rejected"]).strip()
        if chosen == rejected:
            report.errors.append(
                f"line {line_num}: chosen and rejected must differ"
            )

    return report


def validate_sft_dataset(path: Path | str, *, require_all_task_types: bool = False) -> ValidationReport:
    """Validate SFT JSONL; optionally require all 12 task types."""
    report = validate_sft_jsonl(path)
    if require_all_task_types and report.ok:
        missing_types = sorted(SFT_TASK_TYPES - report.task_types)
        if missing_types:
            report.errors.append(
                f"missing task types: {', '.join(missing_types)}"
            )
    return report
