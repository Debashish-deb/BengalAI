"""Hugging Face + PEFT + TRL training backend (optional deps)."""

from __future__ import annotations

import inspect
import json
import os
import warnings
from pathlib import Path
from typing import Any

from banglaai_core.config import storage_path
from banglaai_core.paths import resolve_path
from banglaai_core.tracking import RunMetadata
from banglaai_train.backends.base import TrainingBackend

_REQUIRED_BY_RUN_TYPE: dict[str, tuple[str, ...]] = {
    "cpt": ("base_model", "dataset_manifest", "output_dir", "hyperparameters"),
    "sft": ("base_checkpoint", "dataset_manifest", "output_dir", "hyperparameters"),
    "dpo": ("base_checkpoint", "dataset_manifest", "output_dir", "hyperparameters"),
}

_OPTIONAL_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("peft", "peft"),
    ("trl", "trl"),
)


class HuggingFaceBackend(TrainingBackend):
    name = "huggingface"

    def validate_config(self, *, run_type: str, config: dict[str, Any]) -> dict[str, Any]:
        missing = _missing_fields(run_type, config)
        if missing:
            raise ValueError(f"Missing required config fields for {run_type}: {', '.join(missing)}")

        manifest_path = resolve_path(config["dataset_manifest"])
        if not manifest_path.exists():
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

        output_path = resolve_path(config["output_dir"])
        deps = _dependency_status()
        gpu_available = _cuda_available()

        plan = _build_training_plan(run_type=run_type, config=config, output_dir=output_path)
        manifest_validation = _validate_manifest_for_run_type(
            run_type=run_type,
            manifest_path=manifest_path,
            config=config,
        )
        parallelism_notes = _parallelism_notes(config)

        return {
            "ready": True,
            "backend": self.name,
            "run_type": run_type,
            "manifest_path": str(manifest_path),
            "output_dir": str(output_path),
            "dependencies": deps,
            "cuda_available": gpu_available,
            "allow_train_env": os.environ.get("BANGLAAI_ALLOW_TRAIN") == "1",
            "training_plan": plan,
            "manifest_validation": manifest_validation,
            "parallelism_notes": parallelism_notes,
            "message": "HuggingFace config validated — set BANGLAAI_ALLOW_TRAIN=1 with GPU + deps to train",
        }

    def train(
        self,
        *,
        run_type: str,
        config: dict[str, Any],
        metadata: RunMetadata,
        seed: int | None = None,
        output_dir: Path | None = None,
        resume_from_checkpoint: Path | str | None = None,
    ) -> RunMetadata:
        summary = self.validate_config(run_type=run_type, config=config)
        _assert_train_gates(summary, run_type=run_type, config=config)

        out = output_dir or resolve_path(config["output_dir"])
        out.mkdir(parents=True, exist_ok=True)

        if run_type == "cpt":
            metrics = _run_cpt(
                config=config,
                output_dir=out,
                seed=seed,
                resume_from_checkpoint=resume_from_checkpoint,
            )
            metadata.finish(status="completed", metrics={**summary, **metrics})
        elif run_type == "sft":
            raise RuntimeError(
                "SFT training is not implemented yet. "
                "Dry-run validates config/manifest; wire trl.SFTTrainer before sbatch."
            )
        elif run_type == "dpo":
            raise RuntimeError(
                "DPO training is not implemented yet. "
                "Dry-run validates config/manifest; wire trl.DPOTrainer before sbatch."
            )
        else:
            raise ValueError(f"Unsupported run_type '{run_type}'")

        return metadata


def _missing_fields(run_type: str, config: dict[str, Any]) -> list[str]:
    required = _REQUIRED_BY_RUN_TYPE.get(run_type)
    if required is None:
        raise ValueError(f"Unsupported run_type '{run_type}'")
    return [field for field in required if not config.get(field)]


def _dependency_status() -> dict[str, bool]:
    status: dict[str, bool] = {}
    for label, module in _OPTIONAL_PACKAGES:
        try:
            __import__(module)
            status[label] = True
        except ImportError:
            status[label] = False
    return status


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _assert_train_gates(summary: dict[str, Any], *, run_type: str, config: dict[str, Any]) -> None:
    if os.environ.get("BANGLAAI_ALLOW_TRAIN") != "1":
        raise RuntimeError(
            "Refusing to start HuggingFace training. "
            "Set environment variable BANGLAAI_ALLOW_TRAIN=1 after GPU setup."
        )

    missing_deps = [name for name, ok in summary["dependencies"].items() if not ok]
    if missing_deps:
        raise RuntimeError(
            "Missing optional training dependencies: "
            f"{', '.join(missing_deps)}. Install with: pip install -e '.[train]'"
        )

    if not summary["cuda_available"]:
        raise RuntimeError(
            "No CUDA GPU detected. HuggingFace training requires GPU hardware."
        )

    if run_type == "dpo":
        manifest_validation = summary.get("manifest_validation", {})
        min_pairs = int(config.get("min_preference_pairs", 0))
        record_count = int(manifest_validation.get("record_count", 0))
        if min_pairs and record_count < min_pairs:
            raise RuntimeError(
                f"DPO manifest has {record_count} pairs; "
                f"min_preference_pairs={min_pairs} required before training."
            )


def _build_training_plan(*, run_type: str, config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    hyper = config.get("hyperparameters", {})
    plan: dict[str, Any] = {
        "framework": "transformers+peft+trl",
        "run_type": run_type,
        "output_dir": str(output_dir),
        "max_seq_length": hyper.get("max_seq_length", 4096),
        "seed": hyper.get("seed", 42),
    }

    if run_type == "cpt":
        plan.update(
            {
                "base_model": config["base_model"],
                "learning_rate": hyper.get("learning_rate", 1e-5),
                "max_steps": hyper.get("max_steps", 50000),
                "batch_size_per_gpu": hyper.get("batch_size_per_gpu", 4),
                "trainer_class": "transformers.Trainer",
            }
        )
    elif run_type == "sft":
        plan.update(
            {
                "base_checkpoint": config["base_checkpoint"],
                "method": hyper.get("method", "lora"),
                "lora_rank": hyper.get("lora_rank", 64),
                "trainer_class": "trl.SFTTrainer",
            }
        )
    elif run_type == "dpo":
        plan.update(
            {
                "base_checkpoint": config["base_checkpoint"],
                "beta": hyper.get("beta", 0.2),
                "trainer_class": "trl.DPOTrainer",
            }
        )

    return plan


def _parallelism_notes(config: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    parallelism = config.get("parallelism")
    if not parallelism:
        return notes

    dp = int(parallelism.get("data_parallel", 1))
    if dp > 1 and not _distributed_launch():
        notes.append(
            f"parallelism.data_parallel={dp} set; launch with torchrun --nproc_per_node={dp} for DDP"
        )
    unused = [
        key
        for key in ("tensor_parallel", "pipeline_parallel")
        if key in parallelism and int(parallelism[key]) > 1
    ]
    if unused:
        notes.append(
            "parallelism.{keys} is not implemented yet; CPT uses HF Trainer + torchrun DDP only".format(
                keys=", ".join(unused)
            )
        )
        warnings.warn(notes[-1], stacklevel=3)
    return notes


def _distributed_launch() -> bool:
    world = os.environ.get("WORLD_SIZE")
    if world is not None and int(world) > 1:
        return True
    return os.environ.get("LOCAL_RANK") is not None


def _is_main_process() -> bool:
    rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    return int(rank) == 0


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.is_dir():
        return None
    checkpoints = sorted(
        (p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else -1,
    )
    return str(checkpoints[-1]) if checkpoints else None


def _validate_manifest_for_run_type(
    *,
    run_type: str,
    manifest_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    if run_type == "cpt":
        records = _load_cpt_manifest_records(manifest_path)
        approved = sum(1 for row in records if row.get("license_status") in (None, "approved"))
        return {"record_count": len(records), "approved_rows": approved}

    if run_type == "sft":
        from banglaai_registry.sft_loader import validate_sft_jsonl

        report = validate_sft_jsonl(manifest_path)
        if not report.ok:
            raise ValueError("SFT manifest validation failed: " + "; ".join(report.errors))
        return {
            "record_count": report.record_count,
            "task_types": sorted(report.task_types),
        }

    if run_type == "dpo":
        from banglaai_registry.sft_loader import validate_preference_jsonl

        report = validate_preference_jsonl(manifest_path)
        if not report.ok:
            raise ValueError("DPO manifest validation failed: " + "; ".join(report.errors))
        min_pairs = int(config.get("min_preference_pairs", 0))
        return {
            "record_count": report.record_count,
            "min_preference_pairs": min_pairs,
            "meets_min_pairs": not min_pairs or report.record_count >= min_pairs,
        }

    raise ValueError(f"Unsupported run_type '{run_type}'")


def _load_cpt_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _resolve_cpt_text(record: dict[str, Any], *, staging_root: Path) -> str | None:
    inline = record.get("text")
    if isinstance(inline, str) and inline.strip():
        return inline

    document_id = record.get("document_id")
    if not document_id:
        return None

    text_path = staging_root / f"{document_id}.txt"
    if text_path.is_file():
        return text_path.read_text(encoding="utf-8")

    return None


def _build_cpt_dataset(*, manifest_path: Path, max_seq_length: int):
    from datasets import Dataset

    staging_root = storage_path("staging_root")
    texts: list[str] = []
    skipped = 0

    for record in _load_cpt_manifest_records(manifest_path):
        if record.get("license_status") not in (None, "approved"):
            skipped += 1
            continue
        text = _resolve_cpt_text(record, staging_root=staging_root)
        if not text or not text.strip():
            skipped += 1
            continue
        texts.append(text)

    if not texts:
        raise ValueError(
            f"No training texts resolved from manifest {manifest_path}. "
            "Ensure approved rows have inline 'text' or matching files under staging_root."
        )

    return Dataset.from_dict({"text": texts}), skipped


def _emergency_save(trainer: Any, output_dir: Path, *, tag: str = "failed") -> None:
    if not _is_main_process():
        return
    emergency_dir = output_dir / f"checkpoint-{tag}"
    emergency_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(emergency_dir))
    if getattr(trainer, "processing_class", None) is not None:
        trainer.processing_class.save_pretrained(str(emergency_dir))
    elif getattr(trainer, "tokenizer", None) is not None:
        trainer.tokenizer.save_pretrained(str(emergency_dir))


def _run_cpt(
    *,
    config: dict[str, Any],
    output_dir: Path,
    seed: int | None,
    resume_from_checkpoint: Path | str | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    hyper = config["hyperparameters"]
    model_id = config["base_model"]
    manifest_path = resolve_path(config["dataset_manifest"])
    max_seq_length = int(hyper.get("max_seq_length", 4096))
    run_seed = seed or int(hyper.get("seed", 42))
    save_steps = int(config.get("checkpoint", {}).get("every_n_steps", 1000))

    dataset, skipped_rows = _build_cpt_dataset(
        manifest_path=manifest_path,
        max_seq_length=max_seq_length,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "pad_token_id", None) is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing CPT corpus",
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if hyper.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()

    training_args_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": float(hyper.get("learning_rate", 1e-5)),
        "max_steps": int(hyper.get("max_steps", 50000)),
        "per_device_train_batch_size": int(hyper.get("batch_size_per_gpu", 4)),
        "gradient_accumulation_steps": int(hyper.get("gradient_accumulation_steps", 8)),
        "warmup_ratio": float(hyper.get("warmup_ratio", 0.02)),
        "seed": run_seed,
        "bf16": True,
        "logging_steps": 50,
        "save_steps": save_steps,
        "save_total_limit": int(config.get("checkpoint", {}).get("keep_last_n", 3)),
        "report_to": [],
        "dataloader_pin_memory": True,
        "remove_unused_columns": False,
    }
    dataloader_workers = hyper.get("dataloader_num_workers")
    if dataloader_workers is not None:
        training_args_kwargs["dataloader_num_workers"] = int(dataloader_workers)
    if hyper.get("gradient_checkpointing", False):
        training_args_kwargs["gradient_checkpointing"] = True

    args = TrainingArguments(**training_args_kwargs)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": tokenized,
        "data_collator": collator,
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    resume_path: str | None = None
    if resume_from_checkpoint is not None:
        resume_path = str(resolve_path(resume_from_checkpoint))
    elif _find_latest_checkpoint(output_dir):
        resume_path = _find_latest_checkpoint(output_dir)
        if _is_main_process() and resume_path:
            print(f"[cpt] Resuming from checkpoint: {resume_path}")

    try:
        train_result = trainer.train(resume_from_checkpoint=resume_path)
    except Exception:
        if _is_main_process():
            print(f"[cpt] Training failed — saving emergency checkpoint to {output_dir / 'checkpoint-failed'}")
        _emergency_save(trainer, output_dir, tag="failed")
        raise

    if _is_main_process():
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

    return {
        "run_mode": "cpt",
        "model_id": model_id,
        "dataset_manifest": config["dataset_manifest"],
        "document_count": len(dataset),
        "skipped_rows": skipped_rows,
        "max_seq_length": max_seq_length,
        "global_batch_size": (
            args.per_device_train_batch_size * args.gradient_accumulation_steps
        ),
        "training_arguments": args.to_dict(),
        "train_metrics": train_result.metrics,
    }
