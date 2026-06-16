# Training module guide

Training scripts are **PLACEHOLDER skeletons**. They validate configs and support `--dry-run` but do not execute GPU training.

## Required flags (all scripts)

- `--config` — YAML config path
- `--output-dir` — checkpoint output (optional override)
- `--seed` — random seed
- `--resume-from-checkpoint` — resume path
- `--dry-run` — validate only

## Phases

| Phase | Script | Config |
|-------|--------|--------|
| CPT | `train/train_cpt.py` | `configs/train/cpt_qwen14b_v001.yaml` |
| SFT | `train/train_sft.py` | `configs/train/sft_banglaai_14b_v001.yaml` |
| DPO | `train/train_pref.py` | `configs/train/dpo_banglaai_14b_v001.yaml` |

## Integration checklist

1. Pin base model SHA-256 in config
2. Approve dataset manifest (`license_status: approved`)
3. Record git commit, container digest, and hyperparameters in experiment tracker
4. Run small pilot before scaling (Page 23 GPU hour estimates)

Recommended stack: NeMo Megatron Bridge or HuggingFace Transformers + TRL for SFT/DPO.
