#!/bin/bash
#SBATCH --job-name=banglaai-cpt-smoke
#SBATCH --account=project_2003009
#SBATCH --partition=gputest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=478G
#SBATCH --time=00:15:00
#SBATCH --export=ALL
#SBATCH --output=/scratch/project_2003009/debdebas/train_model/banglaai/logs/cpt_smoke_%j.out
#SBATCH --error=/scratch/project_2003009/debdebas/train_model/banglaai/logs/cpt_smoke_%j.err
# Fast smoke on gputest (15 min walltime, 4× A100). Validates Qwen3 + deps + multi-GPU DDP.
# For a real pilot run use: sbatch scripts/mahti/submit_cpt.slurm (gpumedium, 12h).

set -euo pipefail

SCRATCH_ROOT="/scratch/project_2003009/debdebas/train_model/banglaai"
CODE_DIR="${SCRATCH_ROOT}/code"
SIF="${SCRATCH_ROOT}/banglaai.sif"

# shellcheck source=mahti_env.sh
source "${CODE_DIR}/scripts/mahti/mahti_env.sh"

export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-${HF_TOKEN:-}}"
export BANGLAAI_ALLOW_TRAIN=1
CPT_CONFIG="${BANGLAAI_CPT_CONFIG:-configs/train/cpt_smoke_mahti.yaml}"

if [[ ! -d "${CODE_DIR}" ]]; then
  echo "ERROR: CODE_DIR missing: ${CODE_DIR}" >&2
  exit 1
fi

if [[ ! -f "${CODE_DIR}/${CPT_CONFIG}" ]]; then
  echo "ERROR: CPT config not found: ${CODE_DIR}/${CPT_CONFIG}" >&2
  exit 1
fi

manifest_path="$(grep -E '^dataset_manifest:' "${CODE_DIR}/${CPT_CONFIG}" | awk '{print $2}')"
if [[ -n "${manifest_path}" && ! -f "${manifest_path}" ]]; then
  echo "ERROR: CPT manifest missing: ${manifest_path}" >&2
  exit 1
fi

if [[ -z "${HF_TOKEN}" ]]; then
  echo "ERROR: HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is empty." >&2
  echo "  export HF_TOKEN=hf_xxxxxxxx && sbatch scripts/mahti/submit_cpt_fast.slurm" >&2
  exit 1
fi

mkdir -p "${SCRATCH_ROOT}/logs" "${HF_HOME}" "${SCRATCH_ROOT}/checkpoints"
cd "${CODE_DIR}"

echo "=== Mahti CPT smoke start $(date -Is) ==="
echo "Host: $(hostname)"
echo "Config: ${CPT_CONFIG}"
nvidia-smi || true

verify_qwen3_transformers

NGPU="${SLURM_GPUS_ON_NODE:-4}"
if [[ "${NGPU}" -gt 1 ]]; then
  banglaai_exec torchrun --standalone --nproc_per_node="${NGPU}" \
    train/train_cpt.py --config "${CPT_CONFIG}"
else
  banglaai_exec python train/train_cpt.py --config "${CPT_CONFIG}"
fi

echo "=== Mahti CPT smoke end $(date -Is) ==="
