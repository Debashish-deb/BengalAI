#!/bin/bash
#SBATCH --job-name=banglaai-cpt
#SBATCH --account=project_2003009
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --export=ALL
#SBATCH --output=/scratch/project_2003009/debdebas/train_model/banglaai/logs/cpt_%j.out
#SBATCH --error=/scratch/project_2003009/debdebas/train_model/banglaai/logs/cpt_%j.err
# Full CPT pilot on gpumedium: stable 1× A100 LoRA run over the full manifest.
# Once this path is proven at scale, it can be widened again with a dedicated multi-GPU config.

set -euo pipefail

SCRATCH_ROOT="/scratch/project_2003009/debdebas/train_model/banglaai"
CODE_DIR="${SCRATCH_ROOT}/code"
SIF="${SCRATCH_ROOT}/banglaai.sif"

# shellcheck source=mahti_env.sh
source "${CODE_DIR}/scripts/mahti/mahti_env.sh"


# Gated Qwen3-14B: on the login node run `export HF_TOKEN=...` (or HUGGING_FACE_HUB_TOKEN) before sbatch.
# --export=ALL forwards login-shell vars (including HF_TOKEN) to the compute node.
export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-${HF_TOKEN:-}}"
export BANGLAAI_ALLOW_TRAIN=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
CPT_CONFIG="${BANGLAAI_CPT_CONFIG:-configs/train/cpt_pilot_mahti.yaml}"
MODEL_CACHE_ROOT="${HF_HOME}/models--Qwen--Qwen3-14B-Base/snapshots"

if find "${MODEL_CACHE_ROOT}" -mindepth 2 -maxdepth 2 -name config.json -print -quit 2>/dev/null | grep -q .; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  echo "Using cached Qwen3-14B-Base snapshot from ${MODEL_CACHE_ROOT}"
fi

if [[ ! -d "${CODE_DIR}" ]]; then
  echo "ERROR: CODE_DIR missing: ${CODE_DIR}" >&2
  echo "  Sync repo to scratch or run setup_mahti.sh first." >&2
  exit 1
fi

if [[ ! -f "${CODE_DIR}/${CPT_CONFIG}" ]]; then
  echo "ERROR: CPT config not found: ${CODE_DIR}/${CPT_CONFIG}" >&2
  exit 1
fi

manifest_path="$(grep -E '^dataset_manifest:' "${CODE_DIR}/${CPT_CONFIG}" | awk '{print $2}')"
if [[ -n "${manifest_path}" && ! -f "${manifest_path}" ]]; then
  echo "ERROR: CPT manifest missing: ${manifest_path}" >&2
  echo "  Run setup_mahti.sh or fetch_opensource_corpus.py --ingest on the login node." >&2
  exit 1
fi

if [[ -z "${HF_TOKEN}" && -z "${HF_HUB_OFFLINE:-}" ]]; then
  echo "ERROR: HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is empty." >&2
  echo "  Qwen/Qwen3-14B-Base is gated — export your Hugging Face token on the login node before sbatch:" >&2
  echo "    export HF_TOKEN=hf_xxxxxxxx" >&2
  echo "    sbatch scripts/mahti/submit_cpt.slurm" >&2
  exit 1
fi

if grep -q 'base_model_hash: FILL_ME' "${CODE_DIR}/${CPT_CONFIG}" 2>/dev/null; then
  echo "WARNING: ${CPT_CONFIG} still has base_model_hash: FILL_ME (pilot OK; pin hash before production CPT)." >&2
fi

mkdir -p "${SCRATCH_ROOT}/logs" "${HF_HOME}" "${SCRATCH_ROOT}/checkpoints"

cd "${CODE_DIR}"

echo "=== Mahti CPT start $(date -Is) ==="
echo "Host: $(hostname)"
echo "SIF: ${SIF}"
echo "Config: ${CPT_CONFIG}"
echo "Partition: ${SLURM_JOB_PARTITION:-gpumedium}"
nvidia-smi || true

verify_qwen3_transformers

NGPU="${SLURM_GPUS_ON_NODE:-4}"
echo "Launching CPT with ${NGPU} GPU(s) (torchrun DDP when NGPU>1)"
RESUME_ARG=()
if [[ -n "${BANGLAAI_RESUME_FROM_CHECKPOINT:-}" ]]; then
  RESUME_ARG=(--resume-from-checkpoint "${BANGLAAI_RESUME_FROM_CHECKPOINT}")
fi
if [[ "${NGPU}" -gt 1 ]]; then
  banglaai_exec torchrun --standalone --nproc_per_node="${NGPU}" \
    train/train_cpt.py --config "${CPT_CONFIG}" "${RESUME_ARG[@]}"
else
  banglaai_exec python train/train_cpt.py --config "${CPT_CONFIG}" "${RESUME_ARG[@]}"
fi

echo "=== Mahti CPT end $(date -Is) ==="
