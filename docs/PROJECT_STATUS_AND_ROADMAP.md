# BanglaAI — Project Status & Roadmap

**Last updated:** 2026-06-16  
**Repository:** [https://github.com/Debashish-deb/BengalAI](https://github.com/Debashish-deb/BengalAI)  
**Local workspace:** `/home/debdeba/Documents/peronsal`

---

## Executive summary

BanglaAI is a Bangla-first LLM platform (conversation, tutoring, writing, summarization, translation, reasoning) with an integrated voice/TTS prep pipeline. The **build phase is complete**: data registry, normalization, eval harness, API, web UI, and training scaffolding all pass local verification (75+ unit tests, e2e pipeline, build verifier).

**Training phase is in progress on CSC Mahti.** Container-based CPT on 4× A100 40GB is configured; a Qwen3/transformers overlay bug (job 6846717) is fixed locally and ready to rsync. Optimized configs use **torchrun 4-GPU DDP**, gradient checkpointing, and higher batch sizes. Two submit paths exist: **gputest** (15 min smoke) and **gpumedium** (pilot/production).

**Next immediate actions:** rsync fixes → export `HF_TOKEN` → `sbatch submit_cpt_fast.slurm` (smoke) → `submit_cpt.slurm` (pilot) → baseline eval on GPU → scale corpus.

---

## What was built

### Platform structure

```
configs/          Project, train, eval, serve, voice YAML
data/             raw → staging → curated + manifests + audits
src/
  banglaai_core/        Paths, config, experiment tracking
  banglaai_registry/    Source CSV, provenance, manifest JSONL
  banglaai_normalize/   Unicode NFC, script ratio, OCR cleanup
  banglaai_pipeline/    Lang ID, dedup, quality, PII, ingest
  banglaai_tokenizer/   Fertility analysis
  banglaai_eval/        7 benchmark suites, scorers, inference client
  banglaai_train/       CPT / SFT / DPO runners (HuggingFace backend wired)
  banglaai_services/    Router, safety, inference backends, voice prep
services/
  banglaai_api/         OpenAI-compatible API + web UI
  banglaai_eval_worker/ Batch eval runner
  banglaai_dashboard/   Eval report aggregator
frontend/web/         Bangla chat UI
eval_suites/          7 benchmark suites
train/                CPT / SFT / DPO entrypoints
scripts/mahti/        CSC Mahti Singularity + SLURM workflow
containers/           banglaai.def, verify_image.sh
```

### Packages & capabilities

| Area | Status |
|------|--------|
| Data registry + legal audit (11 open sources) | ✅ Working |
| Ingest pipeline (normalize, lang ID, dedup, PII) | ✅ Working |
| 7 eval suites + mock/live inference | ✅ Working |
| Experiment tracking (`runs/`) | ✅ Working |
| OpenAI-compatible API + safety + router | ✅ Working |
| Web UI (`frontend/web/`) | ✅ Working |
| HuggingFace CPT backend (real train, not dry-run only) | ✅ Wired |
| SFT / DPO backends | ⚙️ Config + dry-run (train wiring deferred) |
| vLLM production serving | ⚙️ Config ready (needs checkpoint) |
| Mahti GPU training workflow | ⚙️ Ready after Qwen3 fix rsync |

### Voice / TTS integration (Phase C)

BanglaAI text LLM and Bengali TTS from [droid-news-server](https://github.com/Debashish-deb/droid-news-server) run on **separate pipelines** by design.

| Component | Status |
|-----------|--------|
| `configs/voice.yaml` | `voice_pipeline: active` |
| `banglaai_services.voice` | Full prep: normalize → pronunciation → lexicon → fluency → chunk |
| API routes | `GET /v1/voice/readiness`, `POST /v1/voice/prepare` |
| Chat alias | `banglaai-news-script` — broadcast-style Bengali + auto voice prep |
| droid assets | JSON lexicon/pronunciation rules under `external/droid-news-server/` |
| Neural TTS (VITS/coqui) | 📋 Deferred — system TTS via Flutter today |

See [`VOICE_INTEGRATION.md`](VOICE_INTEGRATION.md) for architecture and curl examples.

---

## Local verification status

| Check | Result | Date |
|-------|--------|------|
| `pytest -q` | **PASS** (75+ tests across 14 modules) | 2026-06-16 |
| `bash scripts/e2e.sh` | **PASS** | 2026-06-16 |
| `python scripts/verify_build.py` | **PASS** (BUILD PHASE COMPLETE) | 2026-06-16 |
| Voice pipeline tests | **PASS** (`test_voice.py`, `test_api_voice.py`) | 2026-06-16 |
| HF local chat (mock / hf_local backend) | **PASS** | 2026-06-16 |
| Open-source corpus fetch + ingest | **PASS** (~19 docs, 13 approved) | 2026-06-16 |
| CPT dry-run (local CPU) | **PASS** | 2026-06-16 |
| GPU CPT on Mahti | **BLOCKED → FIXED** (see Mahti section) | 2026-06-16 |

---

## CSC Mahti — full detail

### Access & paths

| Item | Value |
|------|-------|
| Login | `debdebas@mahti.csc.fi` |
| Project account | `project_2003009` |
| Scratch root | `/scratch/project_2003009/debdebas/train_model/banglaai` |
| Container | `.../banglaai/banglaai.sif` (or CSC PyTorch fallback + `.pydeps` overlay) |
| Code on scratch | `.../banglaai/code` |
| HF cache | `.../banglaai/.cache/huggingface` |
| Python deps overlay | `.../banglaai/.pydeps` (transformers 4.51.3 for Qwen3) |
| Logs | `.../banglaai/logs/cpt_*.out`, `cpt_smoke_*.out` |

### GPU partitions (verified 2026-06-16)

| Partition | State | GPUs / node | RAM | Walltime | Best for |
|-----------|-------|-------------|-----|----------|----------|
| **gputest** | UP (1 idle node) | 4× NVIDIA A100-SXM4 **40GB** | ~490 GB | **15 min** | Fast smoke: deps, Qwen3 load, DDP sanity |
| **gpumedium** | UP (~19 mixed nodes) | 4× A100 40GB + NVMe 3.5 TB | ~490 GB | 12 h | Pilot CPT (500 steps) and production CPT |
| **gpusmall** | UP | 1–2× A100 (some nodes have MIG slices) | ~490 GB | 12 h | Fallback / single-GPU debug (slower queue tradeoff unclear) |
| **gpularge** | N/A on Mahti | — | — | — | Use Roihu/LUMI for larger jobs |

Node specs (gpumedium/gputest): **256 CPUs**, **490 GB RAM**, **NVLink within node**, driver 535.x, CUDA 12.2.

**Mahti decommission:** scheduled August 2026 — plan Roihu/LUMI migration for long CPT runs.

### Job history

| Job ID | Partition | State | Duration | Notes |
|--------|-----------|-------|----------|-------|
| 6846197 | gpumedium | FAILED | 0s | Early setup failure |
| 6846209 | gpumedium | CANCELLED | 0s | User-cancelled before start |
| 6846441 | gpumedium | CANCELLED | 0s | User-cancelled |
| 6846623 | gpumedium | CANCELLED | 0s | User-cancelled |
| 6846642 | gpumedium | CANCELLED | 0s | User-cancelled |
| **6846717** | gpumedium | **FAILED** | **29s** | **Qwen3 error — root cause fixed** |

#### Job 6846717 — root cause & fix

**Error:**
```
ValueError: The checkpoint you are trying to load has model type `qwen3` but Transformers does not recognize this architecture.
```

**Cause:** Container ships transformers &lt; 4.51. Overlay installs `transformers==4.51.3` to `.pydeps`, but **Apptainer refused to forward `PYTHONPATH`** because `mahti_env.sh` exported `PYTHONPATH=code/src` on the host — training used `/usr/local/lib/python3.9/site-packages/transformers` instead of the overlay.

**Fix (2026-06-16):**
1. Remove global `PYTHONPATH` export from `mahti_env.sh`
2. `unset PYTHONPATH` before `apptainer exec`; set `PYTHONPATH=.pydeps:code/src` inside container
3. Add `verify_qwen3_transformers()` preflight in submit scripts
4. Launch with `torchrun --nproc_per_node=4` for full-node DDP
5. Pin overlay stamp: `.pydeps/.installed_torch22_v5_qwen3`
6. Redirect `HOME` / DeepSpeed / Triton caches to scratch (compute nodes have read-only `/users`)

### How to submit

**1. Sync code from laptop:**
```bash
rsync -avz --delete \
  --exclude '.venv/' --exclude '.git/' --exclude 'checkpoints/' --exclude 'data/raw/' \
  /home/debdeba/Documents/peronsal/ \
  debdebas@mahti.csc.fi:/scratch/project_2003009/debdebas/train_model/banglaai/code/
```

**2. On Mahti login node:**
```bash
ssh debdebas@mahti.csc.fi
cd /scratch/project_2003009/debdebas/train_model/banglaai/code
export HF_TOKEN=hf_xxxxxxxx   # required for gated Qwen/Qwen3-14B-Base
```

**3. Fast smoke (gputest, ~15 min, 100 steps):**
```bash
sbatch scripts/mahti/submit_cpt_fast.slurm
# uses configs/train/cpt_smoke_mahti.yaml
```

**4. Pilot CPT (gpumedium, ~1 h, 500 steps, 4-GPU DDP):**
```bash
export BANGLAAI_CPT_CONFIG=configs/train/cpt_pilot_mahti.yaml   # default in submit_cpt.slurm
sbatch scripts/mahti/submit_cpt.slurm
```

**5. Production CPT (gpumedium, 50K steps):**
```bash
export BANGLAAI_CPT_CONFIG=configs/train/cpt_qwen14b_mahti.yaml
sbatch scripts/mahti/submit_cpt.slurm
```

**Monitor:**
```bash
squeue -u $USER
tail -f /scratch/project_2003009/debdebas/train_model/banglaai/logs/cpt_smoke_*.out
```

### Optimized training configs (speed)

| Config | Partition | Steps | batch/GPU | grad accum | seq len | Global batch (4 GPU) | Est. time |
|--------|-----------|-------|-----------|------------|---------|----------------------|-----------|
| `cpt_smoke_mahti.yaml` | gputest | 100 | 1 | 2 | 1024 | 8 | ~15 min |
| `cpt_pilot_mahti.yaml` | gpumedium | 500 | 2 | 4 | 2048 | 32 | ~1 h |
| `cpt_qwen14b_mahti.yaml` | gpumedium | 50000 | 4 | 4 | 4096 | 64 | days |

All configs use **gradient checkpointing** and **dataloader_num_workers** (4–8). DDP via `torchrun --standalone --nproc_per_node=4`.

### HF_TOKEN & transformers overlay

- **HF_TOKEN:** Export on login node before `sbatch`; `--export=ALL` forwards to compute node. Without it, submit scripts exit early with instructions.
- **Transformers overlay:** First run installs to `.pydeps` (~5 min one-time). Preflight `verify_qwen3_transformers` asserts `qwen3` in `CONFIG_MAPPING`.
- **Container rebuild:** Optional if using custom `banglaai.sif`; fallback CSC PyTorch SIF + overlay is sufficient.

### Manual dry-run on compute node

```bash
srun --account=project_2003009 --partition=gputest --time=00:10:00 \
  --gres=gpu:a100:1 --mem=32G --pty bash
cd /scratch/project_2003009/debdebas/train_model/banglaai/code
source scripts/mahti/mahti_env.sh
export HF_TOKEN=hf_xxxxxxxx
export BANGLAAI_ALLOW_TRAIN=1
verify_qwen3_transformers
banglaai_exec python train/train_cpt.py --config configs/train/cpt_smoke_mahti.yaml --dry-run
```

---

## Training phases

| Phase | Config | Status | Notes |
|-------|--------|--------|-------|
| **CPT pilot (smoke)** | `cpt_smoke_mahti.yaml` | Ready to submit | Validates infra |
| **CPT pilot** | `cpt_pilot_mahti.yaml` | Ready to submit | 500 steps, pilot corpus |
| **CPT full** | `cpt_qwen14b_mahti.yaml` | Blocked on corpus scale | Needs 100B+ token curated mix |
| **SFT** | `sft_banglaai_14b_mahti.yaml` | Deferred | Backend train loop not wired |
| **DPO** | `dpo_banglaai_14b_mahti.yaml` | Deferred | Preference data + backend |
| **Baseline eval (Day 21)** | 7 suites × real base model | Not started | Needs GPU + HF_TOKEN |

### Deferred items

1. Fill `base_model_hash` after downloading Qwen3-14B to scratch
2. Promote conditional sources (C4, OSCAR, FineWeb) to curated tier with license filter
3. Wire SFT/DPO HuggingFace train loops (currently dry-run)
4. Scale corpus from ~26K pilot tokens to production budget
5. NeMo / multi-node (6× gpumedium = 24 GPU) — config fields exist, not implemented
6. vLLM deploy after CPT checkpoint

---

## Future roadmap (realistic)

| Priority | Milestone | Target | Dependencies |
|----------|-----------|--------|--------------|
| **P0** | Mahti smoke + pilot CPT green | Jun 2026 | HF_TOKEN, rsync fix |
| **P0** | Baseline eval on Qwen3-14B (7 suites) | Jun 2026 | GPU job, HF_TOKEN |
| **P1** | Curated corpus v1 (filtered web crawl) | Jul 2026 | Legal review, ingest scale-up |
| **P1** | Full CPT on Mahti (50K steps) | Jul 2026 | Corpus v1, Mahti availability |
| **P2** | SFT backend + instruction data | Aug 2026 | CPT checkpoint, SFT manifests |
| **P2** | DPO + preference data | Sep 2026 | SFT checkpoint |
| **P2** | vLLM staging deploy | Sep 2026 | SFT checkpoint |
| **P3** | Roihu/LUMI migration (Mahti EOL Aug 2026) | Aug 2026 | New container, account |
| **P3** | Neural TTS service (Phase C) | Q4 2026 | Separate GPU, droid roadmap |
| **P4** | Native Track B foundation model | Q3–Q4 2026 | Long-term research |

---

## Known gaps and risks

| Gap / risk | Impact | Mitigation |
|------------|--------|------------|
| Mahti decommission Aug 2026 | Long jobs may not finish | Start pilot now; plan Roihu |
| Pilot corpus ~26K tokens | CPT won't improve model meaningfully | Use pilot for infra only; scale data for real CPT |
| `base_model_hash: FILL_ME` | Reproducibility | Pin after HF download |
| SFT/DPO not wired | Can't complete alignment phase | Implement after CPT pilot |
| Conditional sources in staging | License ambiguity for production mix | Run promotion filter |
| HF gated model | Jobs fail without token | Document + early exit in SLURM |
| Single-node DDP only | No multi-node yet | Sufficient for 14B pilot on 4× A100 |
| English perplexity monitoring | Off in pilot | Enable for production CPT |

---

## Related docs

| Doc | Purpose |
|-----|---------|
| [`MAHTI.md`](MAHTI.md) | Mahti runbook (sync, build, troubleshoot) |
| [`TRAINING_PHASE.md`](TRAINING_PHASE.md) | Step-by-step training phase guide |
| [`BUILD_READINESS.md`](BUILD_READINESS.md) | Day 7 gate checklist |
| [`VOICE_INTEGRATION.md`](VOICE_INTEGRATION.md) | droid-news-server TTS integration |
| [`DATA_STRATEGY.md`](DATA_STRATEGY.md) | Phase A/B/C data plan |
| [`architecture.md`](architecture.md) | System architecture |
