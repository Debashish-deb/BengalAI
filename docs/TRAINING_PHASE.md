# BanglaAI Training Phase Runbook

> **Full project status, Mahti runbook detail, and roadmap:** [`docs/PROJECT_STATUS_AND_ROADMAP.md`](PROJECT_STATUS_AND_ROADMAP.md)

Step-by-step guide for the **training phase** (Pages 27–30). This document covers infrastructure validation and the sequence through staging deploy. **Do not run GPU training until compute is provisioned and configs are filled.**

## Prerequisites

```bash
cd /home/debdeba/Documents/peronsal
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,serve,train]"
pytest
```

Optional: set `BANGLAAI_ROOT` if the repo is not at the default path.

---

## Step 1 — Fill `configs/project.yaml`

Edit compute and storage placeholders before any real training:

```yaml
compute:
  gpu_type: A100-80GB          # e.g. H100, A100-80GB
  gpu_count: 8
  gpu_memory_gb_each: 80
  interconnect: NVLink
  host_ram_gb: 512
  network_gbps: 100

storage:
  iops_estimate: 50000         # shared filesystem IOPS budget
```

Also update `base_model_hash` in train configs after downloading the base checkpoint (Step 2).

---

## Step 2 — Download base model

Pick a candidate from `configs/project.yaml` (`base_model_candidates`). Example with Hugging Face CLI:

```bash
huggingface-cli login   # if gated model
huggingface-cli download Qwen/Qwen3-14B-Base --local-dir checkpoints/base/Qwen3-14B-Base
```

Record SHA-256 of the snapshot and set `base_model_hash` in `configs/train/cpt_qwen14b_v001.yaml`.

For SFT/DPO, point `base_checkpoint` at CPT/SFT output dirs once those exist.

---

## Step 3 — Baseline eval (Page 27 gate)

Run all seven suites with mock inference (no GPU, no live API):

```bash
# Validate configs + task files only
python scripts/baseline_eval.py --dry-run

# Full mock-scored baseline (recommended Page 27 artifact)
python scripts/baseline_eval.py --use-mock --model Qwen/Qwen3-14B-Base
```

Output: `eval/reports/baseline_gate_page27_<date>_mock.json` (or `_dry_run.json`).

Compare against base model on live endpoint when API is up:

```bash
uvicorn services.banglaai_api.app:app --host 0.0.0.0 --port 8080
python scripts/baseline_eval.py --model Qwen/Qwen3-14B-Base
```

Individual suite (optional):

```bash
python eval/run_all.py --suite bangla_core_v001 --use-mock
python eval/run_all.py --suite bangla_core_v001 --dry-run
```

---

## Step 4 — Validate training configs (dry-run)

All train configs use `backend: huggingface` when GPU + deps are ready (dry-run validates without GPU).

```bash
python train/train_cpt.py --config configs/train/cpt_qwen14b_v001.yaml --dry-run
python train/train_sft.py --config configs/train/sft_banglaai_14b_v001.yaml --dry-run
python train/train_pref.py --config configs/train/dpo_banglaai_14b_v001.yaml --dry-run
```

With HuggingFace backend (after editing `backend: huggingface` in YAML):

```bash
python train/train_cpt.py --config configs/train/cpt_qwen14b_v001.yaml --dry-run
```

Dry-run writes run metadata to `runs/` with `status=dry_run_validated`.

---

## Step 5 — CPT pilot (Page 28)

1. Ensure `data/manifests/bangla_cpt_v001.jsonl` is populated via ingest pipeline (on Mahti: `.../manifests/bangla_cpt_v001.jsonl` via `project.mahti.yaml`).
2. Set `backend: huggingface` in `configs/train/cpt_qwen14b_v001.yaml` (or use `configs/train/cpt_pilot_mahti.yaml` on Mahti).
3. Fill `hyperparameters`, `parallelism` (documented only — single-process Trainer today), and `monitoring.wandb_project`.
4. Dry-run, then launch (GPU required):

```bash
export BANGLAAI_ALLOW_TRAIN=1
export WANDB_PROJECT=banglaai-cpt   # optional
python train/train_cpt.py --config configs/train/cpt_qwen14b_v001.yaml
```

On Mahti (pilot smoke, 1000 steps):

```bash
export HF_TOKEN=hf_xxxxxxxx
export BANGLAAI_CPT_CONFIG=configs/train/cpt_pilot_mahti.yaml   # optional override
sbatch scripts/mahti/submit_cpt.slurm
```

Checkpoint output: `checkpoints/banglaai-cpt-14b-v001/` (per config).

---

## Step 6 — SFT (Page 29)

1. Point `base_checkpoint` to CPT best checkpoint.
2. Build instruction manifest `data/manifests/bangla_sft_v001.jsonl`.
3. Dry-run, then train:

```bash
export BANGLAAI_ALLOW_TRAIN=1
python train/train_sft.py --config configs/train/sft_banglaai_14b_v001.yaml
```

---

## Step 7 — DPO preference tuning (Page 30)

1. Point `base_checkpoint` to SFT best checkpoint.
2. Ensure ≥ `min_preference_pairs` rows in `data/manifests/bangla_pref_v001.jsonl`.
3. Dry-run, then train:

```bash
export BANGLAAI_ALLOW_TRAIN=1
python train/train_pref.py --config configs/train/dpo_banglaai_14b_v001.yaml
```

---

## Step 8 — Safety tuning

Re-run safety suite before/after DPO:

```bash
python eval/run_all.py --suite bangla_safety_v001 --use-mock
python eval/run_all.py --suite bangla_hallucination_v001 --use-mock
```

Apply safety filters in `banglaai_services` and re-eval with live endpoint. Update `model_aliases.banglaai-chat-safe` in `configs/project.yaml` when a safety-tuned checkpoint is promoted.

---

## Step 9 — Staging deploy

1. Export merged checkpoint for vLLM.
2. Configure serve profile:

```bash
# Edit configs/serve/vllm_banglaai_14b.yaml with checkpoint path
export BANGLAAI_VLLM_URL=http://localhost:8000/v1
uvicorn services.banglaai_api.app:app --host 0.0.0.0 --port 8080
```

3. Regression eval on staging:

```bash
python scripts/baseline_eval.py --model banglaai-chat-latest
```

4. Update `model_aliases.banglaai-chat-latest` in `configs/project.yaml`.

---

## Backend reference

| `backend:` value | Behavior |
|------------------|----------|
| `placeholder` | Dry-run validates; train exits with setup message |
| `huggingface` | Dry-run validates deps/manifest; train requires `BANGLAAI_ALLOW_TRAIN=1`, CUDA, and `pip install -e '.[train]'` |

---

## Environment variables

| Variable | Required for | Purpose |
|----------|--------------|---------|
| `BANGLAAI_ALLOW_TRAIN=1` | Real HF train | Opt-in guard against accidental GPU jobs |
| `BANGLAAI_ROOT` | Optional | Override repo root detection |
| `BANGLAAI_VLLM_URL` | Live eval / API | vLLM OpenAI-compatible endpoint |
| `WANDB_PROJECT` | CPT monitoring | Weights & Biases project name |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Gated models | Hugging Face download auth |

---

## Config fields checklist (before first real run)

**`configs/project.yaml`:** `compute.*`, `storage.iops_estimate`, model aliases after release.

**`configs/train/cpt_qwen14b_v001.yaml`:** `backend`, `base_model_hash`, `dataset_manifest`, `output_dir`, hyperparameters, parallelism.

**`configs/train/sft_banglaai_14b_v001.yaml`:** `backend`, `base_checkpoint`, SFT manifest, LoRA hyperparameters.

**`configs/train/dpo_banglaai_14b_v001.yaml`:** `backend`, `base_checkpoint`, preference manifest, `min_preference_pairs`.

**Manifests:** CPT/SFT/DPO JSONL under `data/manifests/` with provenance from registry ingest.

---

## CSC Mahti (Singularity workflow)

For GPU training on [CSC Mahti](https://docs.csc.fi/computing/systems-mahti/), use the **Apptainer/Singularity container** under scratch — **no conda and no scratch venv**. Full step-by-step guide: [`docs/MAHTI.md`](MAHTI.md).

| Item | Path |
|------|------|
| Scratch root | `/scratch/project_2003009/debdebas/train_model/banglaai` |
| Container | `.../banglaai.sif` |
| Code on scratch | `.../banglaai/code` |
| SLURM account | `project_2003009` |
| GPU partition | `gpumedium` (4× A100 40GB / node) |

### Quick start on Mahti

```bash
ssh debdebas@mahti.csc.fi
cd /scratch/project_2003009/debdebas/train_model/banglaai/code

# Build container on login node (once)
bash scripts/mahti/build_singularity.sh
# Or faster: bash scripts/mahti/pull_singularity.sh  # extends CSC PyTorch SIF

# After build or if peft/trl import fails, use CSC fallback (see docs/MAHTI.md).

# Setup: verify image, fetch pilot corpus, dry-run CPT
bash scripts/mahti/setup_mahti.sh

# Submit full-node CPT (4× A100)
sbatch scripts/mahti/submit_cpt.slurm
```

Jobs invoke training via:

```bash
# Pilot CPT (default in submit_cpt.slurm)
export HF_TOKEN=hf_xxxxxxxx
export BANGLAAI_CPT_CONFIG=configs/train/cpt_pilot_mahti.yaml   # optional
sbatch scripts/mahti/submit_cpt.slurm
```

(`banglaai_exec` in `scripts/mahti/mahti_env.sh` wraps Singularity; production CPT uses `configs/train/cpt_qwen14b_mahti.yaml`.)

**Verified 2026-06-16:** SSH works; `gpumedium`/`gpusmall`/`gputest` are UP; scratch ~13 TB free; CPT dry-run validated via container fallback when `banglaai.sif` is not yet built.

---

## Voice / TTS (Phase C — parallel track)

LLM training (CPT/SFT/DPO) does **not** depend on voice assets. After SFT, use the `banglaai-news-script` alias for broadcast-style Bengali suited to reading aloud.

Voice text prep is wired separately:

- Config: `configs/voice.yaml` (`BANGLAAI_VOICE_CONFIG` override optional)
- Service: `banglaai_services.voice.prepare_text_for_tts()`
- API: `GET /v1/voice/readiness`, `POST /v1/voice/prepare`
- Offline check: `python3 scripts/voice_prepare.py --readiness`

See [`VOICE_INTEGRATION.md`](VOICE_INTEGRATION.md) for droid-news-server asset paths and curl examples.
