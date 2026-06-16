"""Tests for SFT and preference JSONL validation."""

from pathlib import Path

import pytest

from banglaai_core.paths import get_repo_root
from banglaai_registry.sft_loader import (
    DatasetValidationError,
    SFT_TASK_TYPES,
    validate_preference_jsonl,
    validate_sft_dataset,
    validate_sft_jsonl,
)

SFT_SAMPLE = get_repo_root() / "data" / "manifests" / "bangla_sft_v001.jsonl"
PREF_SAMPLE = get_repo_root() / "data" / "manifests" / "bangla_pref_v001.jsonl"


def test_sample_sft_passes_validation():
    report = validate_sft_jsonl(SFT_SAMPLE)
    assert report.ok, report.errors
    assert report.record_count == 12
    assert report.task_types == set(SFT_TASK_TYPES)


def test_sample_sft_covers_all_task_types():
    report = validate_sft_dataset(SFT_SAMPLE, require_all_task_types=True)
    assert report.ok, report.errors


def test_sample_preference_passes_validation():
    report = validate_preference_jsonl(PREF_SAMPLE)
    assert report.ok, report.errors
    assert report.record_count == 5


def test_sft_rejects_unknown_task_type(tmp_path):
    path = tmp_path / "bad_sft.jsonl"
    path.write_text(
        '{"instruction": "x", "response": "y", "task_type": "unknown", "register_label": "bn_formal"}\n',
        encoding="utf-8",
    )
    report = validate_sft_jsonl(path)
    assert not report.ok
    assert any("unknown task_type" in err for err in report.errors)


def test_sft_rejects_invalid_register(tmp_path):
    path = tmp_path / "bad_register.jsonl"
    path.write_text(
        '{"instruction": "x", "response": "y", "task_type": "qa", "register_label": "bn_invalid"}\n',
        encoding="utf-8",
    )
    report = validate_sft_jsonl(path)
    assert not report.ok
    assert any("register_label" in err for err in report.errors)


def test_sft_rejects_missing_fields(tmp_path):
    path = tmp_path / "incomplete.jsonl"
    path.write_text('{"instruction": "only field"}\n', encoding="utf-8")
    report = validate_sft_jsonl(path)
    assert not report.ok
    assert any("missing required fields" in err for err in report.errors)


def test_preference_rejects_identical_chosen_rejected(tmp_path):
    path = tmp_path / "bad_pref.jsonl"
    path.write_text(
        '{"prompt": "q", "chosen": "same", "rejected": "same", "register_label": "bn_formal"}\n',
        encoding="utf-8",
    )
    report = validate_preference_jsonl(path)
    assert not report.ok
    assert any("must differ" in err for err in report.errors)


def test_invalid_json_raises(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="invalid JSON"):
        validate_sft_jsonl(path)
