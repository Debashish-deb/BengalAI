"""Training backend selection and dry-run tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from banglaai_core.paths import get_repo_root
from banglaai_core.tracking import RunMetadata
from banglaai_train.backends import get_backend
from banglaai_train.backends.huggingface import (
    HuggingFaceBackend,
    _build_cpt_dataset,
    _load_cpt_manifest_records,
    _resolve_cpt_text,
)
from banglaai_train.backends.placeholder import PlaceholderBackend
from banglaai_train.runner import run_training

ROOT = get_repo_root()


@pytest.fixture(autouse=True)
def _reset_repo_root_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("BANGLAAI_ROOT", raising=False)
    get_repo_root.cache_clear()
    yield
    monkeypatch.delenv("BANGLAAI_ROOT", raising=False)
    get_repo_root.cache_clear()


def test_get_backend_placeholder():
    backend = get_backend("placeholder")
    assert isinstance(backend, PlaceholderBackend)
    assert backend.name == "placeholder"


def test_get_backend_huggingface():
    backend = get_backend("huggingface")
    assert isinstance(backend, HuggingFaceBackend)
    assert backend.name == "huggingface"


def test_get_backend_unknown():
    with pytest.raises(ValueError, match="Unknown training backend"):
        get_backend("nemo")


def test_huggingface_dry_run_cpt_from_config():
    config_path = ROOT / "configs" / "train" / "cpt_qwen14b_v001.yaml"
    metadata = run_training(run_type="cpt", config_path=config_path, dry_run=True)
    assert metadata.status == "dry_run_validated"
    assert metadata.metrics["backend"] == "huggingface"
    assert metadata.metrics["ready"] is True


def test_runner_selects_backend_from_config(tmp_path: Path):
    source = ROOT / "configs" / "train" / "cpt_qwen14b_v001.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["backend"] = "huggingface"
    config_path = tmp_path / "cpt_hf.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    metadata = run_training(run_type="cpt", config_path=config_path, dry_run=True)
    assert metadata.status == "dry_run_validated"
    assert metadata.metrics["backend"] == "huggingface"
    assert metadata.metrics["run_type"] == "cpt"
    assert "dependencies" in metadata.metrics
    assert "training_plan" in metadata.metrics


def test_huggingface_dry_run_validates_manifest(tmp_path: Path):
    manifest = tmp_path / "tiny.jsonl"
    manifest.write_text('{"text": "বাংলা"}\n', encoding="utf-8")

    config = {
        "backend": "huggingface",
        "run_type": "cpt",
        "base_model": "Qwen/Qwen3-14B-Base",
        "dataset_manifest": str(manifest),
        "output_dir": str(tmp_path / "out"),
        "hyperparameters": {"learning_rate": 1e-5, "max_steps": 10, "seed": 42},
    }
    backend = HuggingFaceBackend()
    summary = backend.validate_config(run_type="cpt", config=config)
    assert summary["ready"] is True
    assert summary["manifest_path"] == str(manifest.resolve())


def test_huggingface_train_blocked_without_allow_env(tmp_path: Path):
    manifest = tmp_path / "tiny.jsonl"
    manifest.write_text('{"text": "বাংলা"}\n', encoding="utf-8")
    config_path = tmp_path / "cpt.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "huggingface",
                "base_model": "Qwen/Qwen3-14B-Base",
                "dataset_manifest": str(manifest),
                "output_dir": str(tmp_path / "out"),
                "hyperparameters": {"learning_rate": 1e-5, "max_steps": 10, "seed": 42},
            }
        ),
        encoding="utf-8",
    )

    os.environ.pop("BANGLAAI_ALLOW_TRAIN", None)
    with pytest.raises(RuntimeError, match="BANGLAAI_ALLOW_TRAIN=1"):
        run_training(run_type="cpt", config_path=config_path, dry_run=False)


def test_huggingface_train_blocked_from_config():
    config_path = ROOT / "configs" / "train" / "cpt_qwen14b_v001.yaml"
    os.environ.pop("BANGLAAI_ALLOW_TRAIN", None)
    with pytest.raises(RuntimeError, match="BANGLAAI_ALLOW_TRAIN=1"):
        run_training(run_type="cpt", config_path=config_path, dry_run=False)


def _write_minimal_project(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "project.yaml").write_text(
        "storage:\n  staging_root: data/staging\n",
        encoding="utf-8",
    )


def test_cpt_manifest_loader_inline_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _write_minimal_project(tmp_path)
    manifest = tmp_path / "tiny.jsonl"
    manifest.write_text(
        json.dumps({"document_id": "doc1", "license_status": "approved", "text": "বাংলা টেক্সট"})
        + "\n",
        encoding="utf-8",
    )
    staging = tmp_path / "data" / "staging"
    staging.mkdir(parents=True)
    monkeypatch.setenv("BANGLAAI_ROOT", str(tmp_path))
    get_repo_root.cache_clear()

    records = _load_cpt_manifest_records(manifest)
    assert len(records) == 1
    assert _resolve_cpt_text(records[0], staging_root=staging) == "বাংলা টেক্সট"

    dataset, skipped = _build_cpt_dataset(manifest_path=manifest, max_seq_length=128)
    assert skipped == 0
    assert len(dataset) == 1
    assert dataset[0]["text"] == "বাংলা টেক্সট"


def test_cpt_manifest_loader_staging_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _write_minimal_project(tmp_path)
    staging = tmp_path / "data" / "staging"
    staging.mkdir(parents=True)
    (staging / "bnai_doc_00000000.txt").write_text("staging corpus", encoding="utf-8")

    manifest = tmp_path / "data" / "manifests" / "tiny.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"document_id": "bnai_doc_00000000", "license_status": "approved"})
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BANGLAAI_ROOT", str(tmp_path))
    get_repo_root.cache_clear()

    dataset, skipped = _build_cpt_dataset(manifest_path=manifest, max_seq_length=128)
    assert skipped == 0
    assert dataset[0]["text"] == "staging corpus"


def test_pilot_mahti_config_exists():
    pilot = ROOT / "configs" / "train" / "cpt_pilot_mahti.yaml"
    assert pilot.is_file()
    cfg = yaml.safe_load(pilot.read_text(encoding="utf-8"))
    assert cfg["hyperparameters"]["max_steps"] == 500
    assert cfg["hyperparameters"]["batch_size_per_gpu"] == 2
    assert cfg["hyperparameters"]["gradient_checkpointing"] is True

    smoke = ROOT / "configs" / "train" / "cpt_smoke_mahti.yaml"
    assert smoke.is_file()
    smoke_cfg = yaml.safe_load(smoke.read_text(encoding="utf-8"))
    assert smoke_cfg["hyperparameters"]["max_steps"] == 100


def test_huggingface_parallelism_notes(tmp_path: Path):
    manifest = tmp_path / "tiny.jsonl"
    manifest.write_text('{"text": "বাংলা"}\n', encoding="utf-8")
    config = {
        "backend": "huggingface",
        "base_model": "Qwen/Qwen3-14B-Base",
        "dataset_manifest": str(manifest),
        "output_dir": str(tmp_path / "out"),
        "hyperparameters": {"learning_rate": 1e-5, "max_steps": 10, "seed": 42},
        "parallelism": {"tensor_parallel": 2, "data_parallel": 2},
    }
    backend = HuggingFaceBackend()
    with pytest.warns(UserWarning, match="parallelism"):
        summary = backend.validate_config(run_type="cpt", config=config)
    assert summary["parallelism_notes"]


def test_huggingface_sft_train_raises_not_implemented(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = tmp_path / "sft.jsonl"
    manifest.write_text(
        '{"instruction": "q", "response": "a", "task_type": "qa", "register_label": "bn_formal"}\n',
        encoding="utf-8",
    )
    config = {
        "backend": "huggingface",
        "base_checkpoint": "checkpoints/cpt/best",
        "dataset_manifest": str(manifest),
        "output_dir": str(tmp_path / "out"),
        "hyperparameters": {"learning_rate": 2e-4, "epochs": 1, "seed": 42},
    }
    monkeypatch.setenv("BANGLAAI_ALLOW_TRAIN", "1")
    monkeypatch.setattr(
        "banglaai_train.backends.huggingface._cuda_available",
        lambda: True,
    )
    backend = HuggingFaceBackend()
    metadata = RunMetadata.create(
        run_type="sft",
        config_path=tmp_path / "cfg.yaml",
        config=config,
    )
    with pytest.raises(RuntimeError, match="SFT training is not implemented"):
        backend.train(run_type="sft", config=config, metadata=metadata)
