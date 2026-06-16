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
    _load_cpt_manifest_records,
    _load_cpt_training_corpus,
    _load_cpt_training_texts,
    _pack_token_sequences,
    _resolve_eval_document_count,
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
    assert metadata.metrics["training_plan"]["finetune_method"] == "lora"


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
    assert summary["memory_notes"]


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

    texts, skipped = _load_cpt_training_texts(manifest_path=manifest)
    assert skipped == 0
    assert texts == ["বাংলা টেক্সট"]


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

    texts, skipped = _load_cpt_training_texts(manifest_path=manifest)
    assert skipped == 0
    assert texts == ["staging corpus"]


def test_cpt_training_corpus_normalizes_and_deduplicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _write_minimal_project(tmp_path)
    manifest = tmp_path / "tiny.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "document_id": "doc1",
                        "license_status": "approved",
                        "clean_sha256": "same",
                        "text": "বাংলা\u200b   ১২৩।।",
                    }
                ),
                json.dumps(
                    {
                        "document_id": "doc2",
                        "license_status": "approved",
                        "clean_sha256": "same",
                        "text": "বাংলা 123।",
                    }
                ),
                json.dumps(
                    {
                        "document_id": "doc3",
                        "license_status": "approved",
                        "text": "ছোট",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BANGLAAI_ROOT", str(tmp_path))
    get_repo_root.cache_clear()

    texts, stats = _load_cpt_training_corpus(
        manifest_path=manifest,
        hyperparameters={"min_document_chars": 5},
    )
    assert texts == ["বাংলা 123।"]
    assert stats["duplicate_skipped"] == 1
    assert stats["short_skipped"] == 1
    assert stats["normalized_docs"] == 1
    assert stats["kept_documents"] == 1


def test_resolve_eval_document_count_respects_ratio_and_cap():
    count = _resolve_eval_document_count(
        total_documents=1_000,
        hyperparameters={"validation_split_ratio": 0.02, "max_eval_documents": 12},
    )
    assert count == 12

    no_eval = _resolve_eval_document_count(
        total_documents=1,
        hyperparameters={"validation_split_ratio": 0.1},
    )
    assert no_eval == 0


def test_pack_token_sequences_keeps_remainder_with_mask():
    packed = _pack_token_sequences(
        [[1, 2, 3], [4, 5]],
        block_size=4,
        eos_token_id=99,
        pad_token_id=0,
        keep_remainder=True,
    )
    assert packed["input_ids"] == [[1, 2, 3, 99], [4, 5, 99, 0]]
    assert packed["attention_mask"] == [[1, 1, 1, 1], [1, 1, 1, 0]]
    assert packed["labels"] == [[1, 2, 3, 99], [4, 5, 99, -100]]


def test_pack_token_sequences_drops_remainder_when_disabled():
    packed = _pack_token_sequences(
        [[1, 2, 3], [4, 5]],
        block_size=4,
        eos_token_id=99,
        pad_token_id=0,
        keep_remainder=False,
    )
    assert packed["input_ids"] == [[1, 2, 3, 99]]
    assert packed["attention_mask"] == [[1, 1, 1, 1]]
    assert packed["labels"] == [[1, 2, 3, 99]]


def test_pilot_mahti_config_exists():
    pilot = ROOT / "configs" / "train" / "cpt_pilot_mahti.yaml"
    assert pilot.is_file()
    cfg = yaml.safe_load(pilot.read_text(encoding="utf-8"))
    assert cfg["hyperparameters"]["max_steps"] == 500
    assert cfg["hyperparameters"]["method"] == "lora"
    assert cfg["hyperparameters"]["batch_size_per_gpu"] == 1
    assert cfg["hyperparameters"]["gradient_checkpointing"] is True
    assert cfg["parallelism"]["data_parallel"] == 1
    assert cfg["distributed"]["strategy"] == "ddp"

    smoke = ROOT / "configs" / "train" / "cpt_smoke_mahti.yaml"
    assert smoke.is_file()
    smoke_cfg = yaml.safe_load(smoke.read_text(encoding="utf-8"))
    assert smoke_cfg["hyperparameters"]["max_steps"] == 20
    assert smoke_cfg["hyperparameters"]["method"] == "lora"


def test_sft_and_dpo_configs_use_stable_lora_defaults():
    sft = ROOT / "configs" / "train" / "sft_banglaai_14b_v001.yaml"
    assert sft.is_file()
    sft_cfg = yaml.safe_load(sft.read_text(encoding="utf-8"))
    assert sft_cfg["hyperparameters"]["method"] == "lora"
    assert sft_cfg["hyperparameters"]["batch_size_per_gpu"] == 1
    assert sft_cfg["hyperparameters"]["gradient_accumulation_steps"] == 4
    assert sft_cfg["hyperparameters"]["max_seq_length"] == 2048
    assert sft_cfg["distributed"]["strategy"] == "ddp"

    dpo = ROOT / "configs" / "train" / "dpo_banglaai_14b_v001.yaml"
    assert dpo.is_file()
    dpo_cfg = yaml.safe_load(dpo.read_text(encoding="utf-8"))
    assert dpo_cfg["hyperparameters"]["method"] == "lora"
    assert dpo_cfg["hyperparameters"]["batch_size_per_gpu"] == 1
    assert dpo_cfg["hyperparameters"]["gradient_accumulation_steps"] == 8
    assert dpo_cfg["hyperparameters"]["max_seq_length"] == 2048
    assert dpo_cfg["distributed"]["strategy"] == "ddp"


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
    assert "distributed.strategy=ddp" in summary["parallelism_notes"][0]


def test_huggingface_lora_plan_exposes_target_modules(tmp_path: Path):
    manifest = tmp_path / "tiny.jsonl"
    manifest.write_text('{"text": "বাংলা"}\n', encoding="utf-8")
    config = {
        "backend": "huggingface",
        "base_model": "Qwen/Qwen3-14B-Base",
        "dataset_manifest": str(manifest),
        "output_dir": str(tmp_path / "out"),
        "hyperparameters": {
            "method": "lora",
            "lora_rank": 32,
            "max_steps": 10,
            "seed": 42,
        },
    }
    summary = HuggingFaceBackend().validate_config(run_type="cpt", config=config)
    assert summary["training_plan"]["finetune_method"] == "lora"
    assert "q_proj" in summary["training_plan"]["target_modules"]


def test_huggingface_sft_validation_exposes_task_and_register_metadata(tmp_path: Path):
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
        "hyperparameters": {
            "method": "lora",
            "lora_rank": 32,
            "learning_rate": 1e-4,
            "batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 4,
            "max_seq_length": 2048,
            "seed": 42,
        },
        "distributed": {"strategy": "ddp"},
    }
    summary = HuggingFaceBackend().validate_config(run_type="sft", config=config)
    assert summary["training_plan"]["finetune_method"] == "lora"
    assert "q_proj" in summary["training_plan"]["target_modules"]
    assert summary["manifest_validation"]["task_types"] == ["qa"]
    assert summary["manifest_validation"]["register_labels"] == ["bn_formal"]


def test_huggingface_dpo_validation_exposes_register_metadata(tmp_path: Path):
    manifest = tmp_path / "pref.jsonl"
    manifest.write_text(
        '{"prompt": "q", "chosen": "better", "rejected": "worse", "register_label": "bn_formal"}\n',
        encoding="utf-8",
    )
    config = {
        "backend": "huggingface",
        "base_checkpoint": "checkpoints/sft/best",
        "dataset_manifest": str(manifest),
        "output_dir": str(tmp_path / "out"),
        "hyperparameters": {
            "method": "lora",
            "lora_rank": 32,
            "beta": 0.2,
            "learning_rate": 1e-6,
            "batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 8,
            "max_seq_length": 2048,
            "seed": 42,
        },
        "distributed": {"strategy": "ddp"},
    }
    summary = HuggingFaceBackend().validate_config(run_type="dpo", config=config)
    assert summary["training_plan"]["finetune_method"] == "lora"
    assert "q_proj" in summary["training_plan"]["target_modules"]
    assert summary["manifest_validation"]["register_labels"] == ["bn_formal"]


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
