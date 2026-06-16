"""Hugging Face + PEFT + TRL training backend (optional deps)."""

from __future__ import annotations

import inspect
import json
import math
import os
import warnings
from hashlib import sha256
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
_SUPPORTED_CPT_METHODS = {"full", "lora"}
_SUPPORTED_DISTRIBUTED_STRATEGIES = {"ddp", "fsdp", "deepspeed"}
_DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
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
        memory_notes = _memory_risk_notes(run_type=run_type, config=config)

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
            "memory_notes": memory_notes,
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

        if run_type == "cpt":
            _assert_train_gates(summary, run_type=run_type, config=config)
            out = output_dir or resolve_path(config["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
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
    distributed = _resolve_distributed_config(config)
    plan: dict[str, Any] = {
        "framework": "transformers+peft+trl",
        "run_type": run_type,
        "output_dir": str(output_dir),
        "max_seq_length": hyper.get("max_seq_length", 4096),
        "seed": hyper.get("seed", 42),
        "precision": hyper.get("precision", "bf16"),
        "distributed_strategy": distributed["strategy"],
    }

    if run_type == "cpt":
        method = _resolve_cpt_method(config)
        plan.update(
            {
                "base_model": config["base_model"],
                "learning_rate": hyper.get("learning_rate", 1e-5),
                "max_steps": hyper.get("max_steps", 50000),
                "batch_size_per_gpu": hyper.get("batch_size_per_gpu", 4),
                "gradient_accumulation_steps": hyper.get("gradient_accumulation_steps", 8),
                "trainer_class": "transformers.Trainer",
                "finetune_method": method,
            }
        )
        if method == "lora":
            plan.update(
                {
                    "lora_rank": hyper.get("lora_rank", 64),
                    "lora_alpha": hyper.get("lora_alpha", 128),
                    "lora_dropout": hyper.get("lora_dropout", 0.05),
                    "target_modules": list(_resolve_lora_target_modules(config)),
                }
            )
    elif run_type == "sft":
        method = str(hyper.get("method", "lora")).lower()
        plan.update(
            {
                "base_checkpoint": config["base_checkpoint"],
                "learning_rate": hyper.get("learning_rate", 2e-4),
                "epochs": hyper.get("epochs", 3),
                "batch_size_per_gpu": hyper.get("batch_size_per_gpu", 2),
                "gradient_accumulation_steps": hyper.get("gradient_accumulation_steps", 1),
                "max_seq_length": hyper.get("max_seq_length", 4096),
                "finetune_method": method,
                "chat_template": config.get("chat_template", "qwen3"),
                "trainer_class": "trl.SFTTrainer",
            }
        )
        if method == "lora":
            plan.update(
                {
                    "lora_rank": hyper.get("lora_rank", 64),
                    "lora_alpha": hyper.get("lora_alpha", 128),
                    "lora_dropout": hyper.get("lora_dropout", 0.05),
                    "target_modules": list(_resolve_lora_target_modules(config)),
                }
            )
    elif run_type == "dpo":
        method = str(hyper.get("method", "lora")).lower()
        plan.update(
            {
                "base_checkpoint": config["base_checkpoint"],
                "beta": hyper.get("beta", 0.2),
                "learning_rate": hyper.get("learning_rate", 5e-7),
                "epochs": hyper.get("epochs", 1),
                "batch_size_per_gpu": hyper.get("batch_size_per_gpu", 2),
                "gradient_accumulation_steps": hyper.get("gradient_accumulation_steps", 1),
                "max_seq_length": hyper.get("max_seq_length", 4096),
                "finetune_method": method,
                "trainer_class": "trl.DPOTrainer",
            }
        )
        if method == "lora":
            plan.update(
                {
                    "lora_rank": hyper.get("lora_rank", 64),
                    "lora_alpha": hyper.get("lora_alpha", 128),
                    "lora_dropout": hyper.get("lora_dropout", 0.05),
                    "target_modules": list(_resolve_lora_target_modules(config)),
                }
            )

    return plan


def _parallelism_notes(config: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    parallelism = config.get("parallelism")
    distributed = _resolve_distributed_config(config)
    notes.append(
        f"distributed.strategy={distributed['strategy']} controls the actual launcher-compatible training mode."
    )
    if not parallelism:
        return notes

    if "data_parallel" in parallelism and not _distributed_launch():
        notes.append(
            "parallelism.data_parallel is a launcher hint only; actual process count comes from "
            "torchrun/srun/accelerate when the job starts."
        )
    unsupported = [
        key
        for key in ("tensor_parallel", "pipeline_parallel")
        if key in parallelism and int(parallelism[key]) > 1
    ]
    if unsupported:
        notes.append(
            "parallelism.{keys} is planning metadata only; the backend does not partition models with "
            "tensor or pipeline parallelism directly.".format(keys=", ".join(unsupported))
        )
        warnings.warn(notes[-1], stacklevel=3)
    return notes


def _memory_risk_notes(*, run_type: str, config: dict[str, Any]) -> list[str]:
    hyper = config.get("hyperparameters", {})
    notes: list[str] = []
    if run_type == "cpt":
        method = _resolve_cpt_method(config)
        model_id = str(config.get("base_model", "")).lower()
    else:
        method = str(hyper.get("method", "lora")).lower()
        model_id = str(config.get("base_checkpoint", "")).lower()
    max_seq_length = int(hyper.get("max_seq_length", 4096))
    batch_size = int(hyper.get("batch_size_per_gpu", 1))
    gradient_accumulation_steps = int(hyper.get("gradient_accumulation_steps", 1))

    if method == "full" and "14b" in model_id and max_seq_length >= 1024 and batch_size >= 1:
        notes.append(
            "Full-parameter tuning on 14B checkpoints is likely to OOM on 40GB GPUs unless you add "
            "FSDP/ZeRO sharding or switch to adapter training."
        )

    if method == "lora" and "14b" in model_id and max_seq_length >= 4096 and batch_size >= 2:
        notes.append(
            "LoRA tuning on 14B checkpoints at 4K context with batch_size_per_gpu>=2 is likely to "
            "be unstable on 40GB GPUs; prefer batch_size_per_gpu=1 with gradient accumulation."
        )

    if run_type in {"sft", "dpo"} and gradient_accumulation_steps <= 1 and batch_size <= 1:
        notes.append(
            "Effective batch size is very small for instruction/preference tuning; increase "
            "gradient_accumulation_steps if throughput allows to improve optimization stability."
        )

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
        (
            p
            for p in output_dir.iterdir()
            if p.is_dir()
            and p.name.startswith("checkpoint-")
            and p.name.split("-", 1)[1].isdigit()
            and (p / "trainer_state.json").is_file()
        ),
        key=lambda p: int(p.name.split("-", 1)[1]),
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
            "register_labels": sorted(report.register_labels),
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
            "register_labels": sorted(report.register_labels),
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


def _build_cpt_dataset(
    *,
    manifest_path: Path,
    max_seq_length: int,
    hyperparameters: dict[str, Any] | None = None,
):
    from datasets import Dataset

    texts, corpus_stats = _load_cpt_training_corpus(
        manifest_path=manifest_path,
        hyperparameters=hyperparameters,
    )
    return Dataset.from_dict({"text": texts}), corpus_stats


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
        Trainer,
        TrainingArguments,
        default_data_collator,
    )

    hyper = config["hyperparameters"]
    model_id = config["base_model"]
    manifest_path = resolve_path(config["dataset_manifest"])
    max_seq_length = int(hyper.get("max_seq_length", 4096))
    run_seed = seed or int(hyper.get("seed", 42))
    save_steps = int(config.get("checkpoint", {}).get("every_n_steps", 1000))
    method = _resolve_cpt_method(config)
    distributed = _resolve_distributed_config(config)
    gradient_checkpointing = bool(hyper.get("gradient_checkpointing", False))
    gradient_checkpointing_kwargs = hyper.get("gradient_checkpointing_kwargs")
    model_kwargs: dict[str, Any] = {
        "torch_dtype": _resolve_torch_dtype(torch, hyper.get("precision", "bf16")),
        "trust_remote_code": True,
        "low_cpu_mem_usage": bool(hyper.get("low_cpu_mem_usage", True)),
    }
    tokenizer_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
    }
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        model_kwargs["local_files_only"] = True
        tokenizer_kwargs["local_files_only"] = True
    attn_implementation = hyper.get("attn_implementation")
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation

    dataset, corpus_stats = _build_cpt_dataset(
        manifest_path=manifest_path,
        max_seq_length=max_seq_length,
        hyperparameters=hyper,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "pad_token_id", None) is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
        )

    def pack_batch(batch: dict[str, list[list[int]]]) -> dict[str, list[list[int]]]:
        return _pack_token_sequences(
            batch["input_ids"],
            block_size=max_seq_length,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            keep_remainder=bool(hyper.get("keep_remainder_block", True)),
        )

    train_source, eval_source, eval_plan = _split_cpt_documents_for_eval(
        dataset=dataset,
        hyperparameters=hyper,
        seed=run_seed,
    )
    packed = _tokenize_and_pack_cpt_dataset(
        dataset=train_source,
        tokenize_batch=tokenize_batch,
        pack_batch=pack_batch,
        hyperparameters=hyper,
        desc_prefix="train",
    )
    eval_dataset = None
    if eval_source is not None and len(eval_source) > 0:
        candidate_eval_dataset = _tokenize_and_pack_cpt_dataset(
            dataset=eval_source,
            tokenize_batch=tokenize_batch,
            pack_batch=pack_batch,
            hyperparameters=hyper,
            desc_prefix="eval",
        )
        if len(candidate_eval_dataset) > 0:
            eval_dataset = candidate_eval_dataset
            eval_plan["packed_eval_sequences"] = len(eval_dataset)
        else:
            eval_plan = {
                **eval_plan,
                "enabled": False,
                "reason": "eval_split_produced_zero_packed_sequences",
                "packed_eval_sequences": 0,
            }

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if method == "lora":
        model = _apply_lora_adapters(model=model, config=config)
    if gradient_checkpointing:
        _enable_gradient_checkpointing(model, gradient_checkpointing_kwargs)
        if method == "lora" and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    training_args_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": float(hyper.get("learning_rate", 1e-5)),
        "max_steps": int(hyper.get("max_steps", 50000)),
        "per_device_train_batch_size": int(hyper.get("batch_size_per_gpu", 4)),
        "gradient_accumulation_steps": int(hyper.get("gradient_accumulation_steps", 8)),
        "warmup_ratio": float(hyper.get("warmup_ratio", 0.02)),
        "seed": run_seed,
        "bf16": _resolve_precision_name(hyper.get("precision", "bf16")) == "bf16",
        "logging_steps": int(hyper.get("logging_steps", 50)),
        "logging_strategy": "steps",
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": int(config.get("checkpoint", {}).get("keep_last_n", 3)),
        "report_to": [],
        "dataloader_pin_memory": True,
        "remove_unused_columns": False,
        "save_safetensors": True,
    }
    optional_training_args = {
        "ddp_find_unused_parameters": hyper.get(
            "ddp_find_unused_parameters",
            False if method == "lora" or gradient_checkpointing else None,
        ),
        "fp16": _resolve_precision_name(hyper.get("precision", "bf16")) == "fp16",
        "gradient_checkpointing": True if gradient_checkpointing else None,
        "gradient_checkpointing_kwargs": gradient_checkpointing_kwargs,
        "lr_scheduler_type": hyper.get("lr_scheduler_type", "cosine"),
        "max_grad_norm": hyper.get("max_grad_norm", 1.0),
        "optim": hyper.get(
            "optimizer",
            "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        ),
        "torch_empty_cache_steps": hyper.get("torch_empty_cache_steps"),
        "weight_decay": hyper.get("weight_decay", 0.01),
    }
    _apply_distributed_training_args(
        training_args_kwargs=training_args_kwargs,
        distributed=distributed,
    )
    dataloader_workers = hyper.get("dataloader_num_workers")
    if dataloader_workers is not None:
        training_args_kwargs["dataloader_num_workers"] = int(dataloader_workers)
        if int(dataloader_workers) > 0:
            optional_training_args["dataloader_persistent_workers"] = True

    if eval_dataset is not None:
        eval_steps = _resolve_eval_steps(config=config, save_steps=save_steps)
        save_steps = min(save_steps, eval_steps)
        training_args_kwargs["save_steps"] = save_steps
    else:
        eval_steps = None

    training_args_params = inspect.signature(TrainingArguments.__init__).parameters
    for key, value in optional_training_args.items():
        if value is not None and key in training_args_params:
            training_args_kwargs[key] = value
    if eval_dataset is not None:
        if "evaluation_strategy" in training_args_params:
            training_args_kwargs["evaluation_strategy"] = "steps"
        elif "eval_strategy" in training_args_params:
            training_args_kwargs["eval_strategy"] = "steps"
        if "eval_steps" in training_args_params and eval_steps is not None:
            training_args_kwargs["eval_steps"] = eval_steps
        if "do_eval" in training_args_params:
            training_args_kwargs["do_eval"] = True
        if "load_best_model_at_end" in training_args_params:
            training_args_kwargs["load_best_model_at_end"] = bool(
                hyper.get("load_best_model_at_end", True)
            )
        if "metric_for_best_model" in training_args_params:
            training_args_kwargs["metric_for_best_model"] = str(
                hyper.get("metric_for_best_model", "eval_loss")
            )
        if "greater_is_better" in training_args_params:
            training_args_kwargs["greater_is_better"] = bool(
                hyper.get("greater_is_better", False)
            )

    args = TrainingArguments(**training_args_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": packed,
        "eval_dataset": eval_dataset,
        "data_collator": default_data_collator,
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    trainer.label_names = ["labels"]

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

    final_eval_metrics = None
    if eval_dataset is not None:
        final_eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)
        if "eval_loss" in final_eval_metrics:
            final_eval_metrics["eval_perplexity"] = _safe_exp(final_eval_metrics["eval_loss"])

    return {
        "run_mode": "cpt",
        "model_id": model_id,
        "finetune_method": method,
        "dataset_manifest": config["dataset_manifest"],
        "document_count": len(dataset),
        "train_document_count": len(train_source),
        "eval_document_count": len(eval_source) if eval_source is not None else 0,
        "skipped_rows": int(corpus_stats["total_skipped"]),
        "corpus_stats": corpus_stats,
        "max_seq_length": max_seq_length,
        "distributed_strategy": distributed["strategy"],
        "packed_sequences": len(packed),
        "eval_packed_sequences": len(eval_dataset) if eval_dataset is not None else 0,
        "eval_plan": eval_plan,
        "global_batch_size": (
            args.per_device_train_batch_size
            * args.gradient_accumulation_steps
            * _world_size()
        ),
        "trainable_parameters": _count_trainable_parameters(model),
        "total_parameters": _count_total_parameters(model),
        "training_arguments": args.to_dict(),
        "train_metrics": train_result.metrics,
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "best_metric": getattr(trainer.state, "best_metric", None),
        "final_eval_metrics": final_eval_metrics,
    }


def _resolve_cpt_method(config: dict[str, Any]) -> str:
    method = str(config.get("hyperparameters", {}).get("method", "full")).lower()
    if method not in _SUPPORTED_CPT_METHODS:
        raise ValueError(
            "Unsupported CPT hyperparameters.method={!r}. Expected one of: {}".format(
                method,
                ", ".join(sorted(_SUPPORTED_CPT_METHODS)),
            )
        )
    return method


def _resolve_lora_target_modules(config: dict[str, Any]) -> tuple[str, ...]:
    hyper = config.get("hyperparameters", {})
    raw = hyper.get("target_modules") or hyper.get("lora_target_modules")
    if not raw:
        return _DEFAULT_LORA_TARGET_MODULES
    if isinstance(raw, str):
        return (raw,)
    return tuple(str(item) for item in raw)


def _resolve_distributed_config(config: dict[str, Any]) -> dict[str, Any]:
    distributed = dict(config.get("distributed") or {})
    strategy = str(distributed.get("strategy", "ddp")).lower()
    if strategy not in _SUPPORTED_DISTRIBUTED_STRATEGIES:
        raise ValueError(
            "Unsupported distributed.strategy={!r}. Expected one of: {}".format(
                strategy,
                ", ".join(sorted(_SUPPORTED_DISTRIBUTED_STRATEGIES)),
            )
        )
    distributed["strategy"] = strategy
    return distributed


def _resolve_precision_name(raw: Any) -> str:
    precision = str(raw or "bf16").lower()
    if precision not in {"bf16", "fp16", "float32"}:
        raise ValueError(
            f"Unsupported hyperparameters.precision={precision!r}. Use bf16, fp16, or float32."
        )
    return precision


def _resolve_torch_dtype(torch: Any, raw_precision: Any):
    precision = _resolve_precision_name(raw_precision)
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def _dataset_map_options(hyper: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    tokenizer_num_proc = hyper.get("tokenizer_num_proc")
    if tokenizer_num_proc is not None:
        options["num_proc"] = int(tokenizer_num_proc)
    return options


def _enable_gradient_checkpointing(model: Any, kwargs: Any) -> None:
    params = inspect.signature(model.gradient_checkpointing_enable).parameters
    if kwargs is not None and "gradient_checkpointing_kwargs" in params:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
        return
    model.gradient_checkpointing_enable()


def _apply_lora_adapters(*, model: Any, config: dict[str, Any]):
    from peft import LoraConfig, get_peft_model

    hyper = config["hyperparameters"]
    lora_cfg = LoraConfig(
        r=int(hyper.get("lora_rank", 64)),
        lora_alpha=int(hyper.get("lora_alpha", 128)),
        lora_dropout=float(hyper.get("lora_dropout", 0.05)),
        target_modules=list(_resolve_lora_target_modules(config)),
        bias=str(hyper.get("lora_bias", "none")),
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_cfg)


def _apply_distributed_training_args(
    *,
    training_args_kwargs: dict[str, Any],
    distributed: dict[str, Any],
) -> None:
    strategy = distributed["strategy"]
    if strategy == "fsdp":
        training_args_kwargs["fsdp"] = distributed.get("fsdp", "full_shard auto_wrap")
        fsdp_config = distributed.get("fsdp_config")
        if fsdp_config is not None:
            training_args_kwargs["fsdp_config"] = fsdp_config
    elif strategy == "deepspeed":
        deepspeed_config = distributed.get("deepspeed_config")
        if not deepspeed_config:
            raise ValueError(
                "distributed.strategy=deepspeed requires distributed.deepspeed_config"
            )
        training_args_kwargs["deepspeed"] = deepspeed_config


def _count_trainable_parameters(model: Any) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def _count_total_parameters(model: Any) -> int:
    return sum(param.numel() for param in model.parameters())


def _load_cpt_training_texts(*, manifest_path: Path) -> tuple[list[str], int]:
    texts, corpus_stats = _load_cpt_training_corpus(manifest_path=manifest_path)
    return texts, int(corpus_stats["total_skipped"])


def _load_cpt_training_corpus(
    *,
    manifest_path: Path,
    hyperparameters: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, int]]:
    from banglaai_normalize.normalize import normalize_bangla

    hyper = hyperparameters or {}
    staging_root = storage_path("staging_root")
    normalize_text = bool(hyper.get("normalize_cpt_text", True))
    deduplicate_exact = bool(hyper.get("deduplicate_exact_text", True))
    min_document_chars = int(hyper.get("min_document_chars", 0))

    texts: list[str] = []
    seen_digests: set[str] = set()
    stats = {
        "manifest_rows": 0,
        "license_skipped": 0,
        "empty_skipped": 0,
        "short_skipped": 0,
        "duplicate_skipped": 0,
        "normalized_docs": 0,
        "kept_documents": 0,
        "total_skipped": 0,
    }

    for record in _load_cpt_manifest_records(manifest_path):
        stats["manifest_rows"] += 1
        if record.get("license_status") not in (None, "approved"):
            stats["license_skipped"] += 1
            continue

        text = _resolve_cpt_text(record, staging_root=staging_root)
        if not text or not text.strip():
            stats["empty_skipped"] += 1
            continue

        processed = text
        if normalize_text:
            normalized = normalize_bangla(processed)
            if normalized != processed:
                stats["normalized_docs"] += 1
            processed = normalized
        processed = processed.strip()

        if min_document_chars and len(processed) < min_document_chars:
            stats["short_skipped"] += 1
            continue

        if deduplicate_exact:
            digest = str(record.get("clean_sha256") or _sha256_text(processed))
            if digest in seen_digests:
                stats["duplicate_skipped"] += 1
                continue
            seen_digests.add(digest)

        texts.append(processed)

    stats["kept_documents"] = len(texts)
    stats["total_skipped"] = (
        stats["license_skipped"]
        + stats["empty_skipped"]
        + stats["short_skipped"]
        + stats["duplicate_skipped"]
    )

    if not texts:
        raise ValueError(
            f"No training texts resolved from manifest {manifest_path}. "
            "Ensure approved rows have inline 'text' or matching files under staging_root."
        )

    return texts, stats


def _tokenize_and_pack_cpt_dataset(
    *,
    dataset: Any,
    tokenize_batch: Any,
    pack_batch: Any,
    hyperparameters: dict[str, Any],
    desc_prefix: str,
):
    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {desc_prefix} CPT corpus",
        **_dataset_map_options(hyperparameters),
    )
    return tokenized.map(
        pack_batch,
        batched=True,
        batch_size=int(hyperparameters.get("packing_batch_size", 1000)),
        remove_columns=tokenized.column_names,
        desc=f"Packing {desc_prefix} tokenized CPT corpus",
    )


def _split_cpt_documents_for_eval(
    *,
    dataset: Any,
    hyperparameters: dict[str, Any],
    seed: int,
) -> tuple[Any, Any | None, dict[str, Any]]:
    eval_documents = _resolve_eval_document_count(
        total_documents=len(dataset),
        hyperparameters=hyperparameters,
    )
    if eval_documents <= 0:
        return dataset, None, {"enabled": False, "reason": "eval_disabled"}

    split = dataset.train_test_split(test_size=eval_documents, seed=seed, shuffle=True)
    return (
        split["train"],
        split["test"],
        {
            "enabled": True,
            "document_level_split": True,
            "eval_documents": eval_documents,
            "validation_split_ratio": float(hyperparameters.get("validation_split_ratio", 0.0)),
        },
    )


def _resolve_eval_document_count(*, total_documents: int, hyperparameters: dict[str, Any]) -> int:
    if total_documents < 2:
        return 0

    eval_ratio = float(hyperparameters.get("validation_split_ratio", 0.0) or 0.0)
    max_eval_documents = hyperparameters.get("max_eval_documents")
    eval_documents = 0

    if eval_ratio > 0:
        eval_documents = max(1, int(round(total_documents * eval_ratio)))
    if max_eval_documents is not None:
        max_eval_documents_int = max(0, int(max_eval_documents))
        if eval_documents > 0:
            eval_documents = min(eval_documents, max_eval_documents_int)
        else:
            eval_documents = min(max_eval_documents_int, total_documents - 1)

    if eval_documents <= 0:
        return 0
    return min(eval_documents, total_documents - 1)


def _resolve_eval_steps(*, config: dict[str, Any], save_steps: int) -> int:
    hyper = config.get("hyperparameters", {})
    explicit_eval_steps = hyper.get("eval_steps")
    if explicit_eval_steps is not None:
        return max(1, int(explicit_eval_steps))

    eval_at_steps = config.get("checkpoint", {}).get("eval_at_steps")
    if isinstance(eval_at_steps, int):
        return max(1, eval_at_steps)
    if isinstance(eval_at_steps, list):
        positive_steps = sorted({int(step) for step in eval_at_steps if int(step) > 0})
        if positive_steps:
            return positive_steps[0]

    return max(1, save_steps)


def _world_size() -> int:
    world = os.environ.get("WORLD_SIZE")
    if world is None:
        return 1
    return max(1, int(world))


def _safe_exp(value: float) -> float:
    return math.exp(min(float(value), 20.0))


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _pack_token_sequences(
    sequences: list[list[int]],
    *,
    block_size: int,
    eos_token_id: int | None,
    pad_token_id: int | None,
    keep_remainder: bool,
) -> dict[str, list[list[int]]]:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    token_stream: list[int] = []
    for sequence in sequences:
        if not sequence:
            continue
        token_stream.extend(sequence)
        if eos_token_id is not None and sequence[-1] != eos_token_id:
            token_stream.append(eos_token_id)

    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []

    cursor = 0
    total_tokens = len(token_stream)
    while cursor + block_size <= total_tokens:
        chunk = token_stream[cursor : cursor + block_size]
        cursor += block_size
        input_ids.append(chunk)
        attention_mask.append([1] * block_size)
        labels.append(chunk.copy())

    remainder = token_stream[cursor:]
    if keep_remainder and remainder:
        if pad_token_id is None:
            raise ValueError("pad_token_id is required when keep_remainder=True")
        remainder_len = len(remainder)
        padded_chunk = remainder + [pad_token_id] * (block_size - remainder_len)
        input_ids.append(padded_chunk)
        attention_mask.append([1] * remainder_len + [0] * (block_size - remainder_len))
        labels.append(remainder + [-100] * (block_size - remainder_len))

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
