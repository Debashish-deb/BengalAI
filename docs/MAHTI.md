# BanglaAI on CSC Mahti

Runbook for training on [CSC Mahti](https://docs.csc.fi/computing/systems-mahti/) using **Singularity/Apptainer only** — no conda, no scratch venv.

| Item | Value |
|------|-------|
| Login | `debdebas@mahti.csc.fi` |
| Project account | `project_2003009` |
| Scratch root | `/scratch/project_2003009/debdebas/train_model/banglaai` |
| Container image | `/scratch/project_2003009/debdebas/train_model/banglaai/banglaai.sif` |
| Code on scratch | `.../banglaai/code` |
| GPU partition | `gpumedium` (4× A100 40GB per node; up to 6 nodes / 24 GPUs) |

### Partition strategy (June 2026)

| Partition | GPUs / node | Walltime | Use when |
|-----------|-------------|----------|----------|
| **gputest** | 4× A100 40GB | 15 min max | Fast smoke: Qwen3 load, deps overlay, torchrun DDP — `submit_cpt_fast.slurm` + `cpt_smoke_mahti.yaml` |
| **gpumedium** | 4× A100 40GB | 12 h | Pilot / production CPT — `submit_cpt.slurm` + `cpt_pilot_mahti.yaml` or `cpt_qwen14b_mahti.yaml` |
| **gpusmall** | 1–2× A100 (MIG slices on some nodes) | 12 h | Fallback when gpumedium queue is long; single-GPU debug only (slower) |
| **gpularge** | — | — | Not available on Mahti (Puhti/Roihu only) |

Check live status: `sinfo -p gputest,gpusmall,gpumedium -o "%P %a %l %D %t %G"`.

Mahti GPU partitions (`gpusmall`, `gpumedium`) were **up** as of June 2026. Mahti is scheduled for decommission in August 2026 — plan migration to Roihu/LUMI for long jobs.

---

## 1. SSH and layout

```bash
ssh debdebas@mahti.csc.fi
df -h /scratch/project_2003009
sinfo -p gpusmall,gpumedium -o "%P %a %l %D %t"
```

Expected scratch layout (created by `setup_mahti.sh`):

```
/scratch/project_2003009/debdebas/train_model/banglaai/
├── banglaai.sif          # training container
├── code/                 # rsync'd repo
├── data/
├── checkpoints/
├── manifests/
├── logs/
└── .cache/
```

---

## 2. Sync code from laptop

From your local machine (replace path):

```bash
rsync -avz --delete \
  --exclude '.venv/' --exclude '.git/' --exclude 'checkpoints/' --exclude 'data/raw/' \
  /home/debdeba/Documents/peronsal/ \
  debdebas@mahti.csc.fi:/scratch/project_2003009/debdebas/train_model/banglaai/code/
```

Or on Mahti with `BANGLAAI_SYNC_SOURCE` set if the repo is reachable from the login node.

---

## 3. Build the container (login node)

**Option A — Docker bootstrap (recommended, reproducible):**

```bash
cd /scratch/project_2003009/debdebas/train_model/banglaai/code
bash scripts/mahti/build_singularity.sh
```

Builds `containers/banglaai.def` → `.../banglaai/banglaai.sif`. Takes ~15–30 minutes on the login node.

**Option B — Extend CSC PyTorch SIF (faster if Docker pull is blocked):**

```bash
bash scripts/mahti/pull_singularity.sh
```

Uses `/appl/soft/ai/singularity/images/pytorch_2.2.1_csc_fix1.sif` as base and pip-installs BanglaAI deps pinned for **torch 2.2.x** (see `containers/banglaai.def`).

**Rebuild required** if an older image pulled `transformers>=4.46` / `peft>=0.13` (needs PyTorch ≥ 2.4 and breaks on CSC base), or if `numpy>=2` was installed (incompatible with torch 2.2.x wheels).

On Mahti (after syncing fixed scripts):

```bash
cd /scratch/project_2003009/debdebas/train_model/banglaai/code
rm -f /scratch/project_2003009/debdebas/train_model/banglaai/banglaai.sif
bash scripts/mahti/pull_singularity.sh   # or build_singularity.sh
bash containers/verify_image.sh
```

**Or copy a locally built image** (skip rebuild on Mahti login node):

```bash
# From laptop — after building banglaai.sif locally
rsync -avP /path/to/local/banglaai.sif \
  debdebas@mahti.csc.fi:/scratch/project_2003009/debdebas/train_model/banglaai/banglaai.sif
```

Then on Mahti:

```bash
bash containers/verify_image.sh
```

---

## 4. One-shot setup

On Mahti login node:

```bash
cd /scratch/project_2003009/debdebas/train_model/banglaai/code
bash scripts/mahti/setup_mahti.sh
```

This will:

1. Create scratch directories
2. Build or verify `banglaai.sif`
3. Fetch a pilot open-source corpus inside the container
4. Run CPT config dry-run inside the container

Environment overrides:

| Variable | Purpose |
|----------|---------|
| `BANGLAAI_SKIP_BUILD=1` | Fail if `.sif` missing instead of building |
| `BANGLAAI_FETCH_MAX_DOCS=5000` | Corpus fetch size |
| `HF_TOKEN` | Gated Hugging Face models |

---

## 5. Submit training jobs

Full single-node GPU node (4× A100 40GB, ~490 GB RAM):

```bash
cd /scratch/project_2003009/debdebas/train_model/banglaai/code
export HF_TOKEN=hf_xxxxxxxx   # required for gated Qwen3-14B-Base
# Pilot smoke (default):
sbatch scripts/mahti/submit_cpt.slurm
# Fast 15-min smoke (gputest, validates Qwen3 + DDP):
# export HF_TOKEN=hf_xxxxxxxx
# sbatch scripts/mahti/submit_cpt_fast.slurm
# Or production CPT:
# export BANGLAAI_CPT_CONFIG=configs/train/cpt_qwen14b_mahti.yaml
# sbatch scripts/mahti/submit_cpt.slurm
```

Other stages:

```bash
sbatch scripts/mahti/submit_sft.slurm
sbatch scripts/mahti/submit_pref.slurm
```

Monitor:

```bash
squeue -u $USER
tail -f /scratch/project_2003009/debdebas/train_model/banglaai/logs/cpt_*.out
```

Jobs run:

```bash
# Default submit_cpt.slurm uses configs/train/cpt_pilot_mahti.yaml
export BANGLAAI_CPT_CONFIG=configs/train/cpt_pilot_mahti.yaml
banglaai_exec python train/train_cpt.py --config "${BANGLAAI_CPT_CONFIG}"
```

(`banglaai_exec` in `scripts/mahti/mahti_env.sh` wraps this.)

---

## 6. Manual container command

```bash
source /scratch/project_2003009/debdebas/train_model/banglaai/code/scripts/mahti/mahti_env.sh
export BANGLAAI_ALLOW_TRAIN=1
banglaai_exec python train/train_cpt.py \
  --config configs/train/cpt_qwen14b_mahti.yaml --dry-run
```

Interactive GPU shell (short test partition):

```bash
sinteractive --account=project_2003009 --partition=gputest --time=00:15:00 \
  --gres=gpu:a100:1 --mem=32G
source scripts/mahti/mahti_env.sh
banglaai_exec nvidia-smi
```

---

## 7. Config files

| File | Purpose |
|------|---------|
| `configs/project.mahti.yaml` | Mahti compute + scratch paths |
| `configs/train/cpt_smoke_mahti.yaml` | gputest smoke (100 steps, 15 min) |
| `configs/train/cpt_pilot_mahti.yaml` | Pilot CPT smoke (500 steps, 4-GPU DDP) |
| `configs/train/cpt_qwen14b_mahti.yaml` | Full CPT on scratch |
| `configs/train/sft_banglaai_14b_mahti.yaml` | SFT on scratch (train not wired yet) |
| `configs/train/dpo_banglaai_14b_mahti.yaml` | DPO on scratch (train not wired yet) |

Set `base_model_hash` after downloading the base checkpoint to scratch.

---

## 8. Troubleshooting

| Issue | Fix |
|-------|-----|
| `singularity: command not found` | Use `apptainer` (Mahti has both at `/usr/bin/`) |
| Build fails on compute node | Build only on **login** node |
| `disk quota exceeded` during build | Build temp uses `$SCRATCH_ROOT/.build/apptainer_tmp`, not login-node `/tmp` |
| `mount ... /scratch/project_2003009 ... doesn't exist in container` during build | `mahti_env.sh` sets `SINGULARITY_BIND` for runtime; build scripts now `unset` bind vars before `apptainer build`. Re-sync scripts and rebuild. Do not `source mahti_env.sh` then run `apptainer build` manually without unsetting binds |
| `mount ... /scratch/project_2003009` during build (tmpdir) | Unset `SINGULARITY_BIND` before build; use `$SCRATCH_ROOT/.build/apptainer_tmp` (scripts handle this) |
| Custom `.sif` not built yet | `banglaai_exec` falls back to CSC `pytorch_2.2.1_csc_fix1.sif` and installs pinned HF deps to `.../banglaai/.pydeps` |
| HF deps conflict with CSC conda | Fallback uses `--no-deps` pins compatible with torch 2.2; do not `pip install` unbounded `transformers` on login node |
| Old image on Mahti (unpinned transformers / numpy 2.x) | Rebuild with fixed `pull_singularity.sh` / `build_singularity.sh`, or `rsync` a fresh local `banglaai.sif` to scratch (see §3) |
| `peft` / `trl` import error after build | Rebuild image — HF stack must stay pinned for torch 2.2.x (`containers/banglaai.def`); run `bash containers/verify_image.sh` |
| `numpy` 2.x / torch 2.2 ABI warnings | Image pins `numpy>=1.24,<2.0`; rebuild if an older image upgraded numpy |
| HF cache warning on **local** verify/exec | `%environment` sets `HF_HOME` to Mahti scratch. Override for local tests: `apptainer exec --env HF_HOME=/tmp/hf_cache banglaai.sif ...` (`verify_image.sh` does this automatically) |
| OOM on 14B CPT | Lower `batch_size_per_gpu` or `max_seq_length` in Mahti YAML |
| HF gated model | Export `HF_TOKEN` before `sbatch` |
| `KeyError: qwen3` / old transformers in container | Fixed: `mahti_env.sh` installs `transformers==4.51.3` to `.pydeps` and **unsets host PYTHONPATH** before exec (Apptainer was ignoring overlay). Run `verify_qwen3_transformers` or resubmit after rsync |
| DeepSpeed `Read-only file system: /users` on compute | Fixed: `HOME`, `TRITON_CACHE_DIR`, `DEEPSPEED_CACHE` redirected to scratch in `mahti_env.sh` |
| Partition down | Check `sinfo -p gpumedium`; try `gputest` smoke or `gpusmall` (1 GPU) |

---

## 9. Alternatives if Mahti is unavailable

- **Puhti** — V100 GPUs (older, smaller memory)
- **Roihu** — GH200 (successor platform)
- **LUMI** — AMD MI250X (different stack; new container needed)

See [CSC GPU ML tutorial](https://docs.csc.fi/support/tutorials/gpu-ml/).
