#!/bin/bash
#SBATCH --job-name=banglaai-dpo
#SBATCH --account=project_2003009
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=478G
#SBATCH --time=12:00:00
#SBATCH --export=ALL
#SBATCH --output=/scratch/project_2003009/debdebas/train_model/banglaai/logs/dpo_%j.out
#SBATCH --error=/scratch/project_2003009/debdebas/train_model/banglaai/logs/dpo_%j.err

set -euo pipefail

SCRATCH_ROOT="/scratch/project_2003009/debdebas/train_model/banglaai"
CODE_DIR="${SCRATCH_ROOT}/code"
SIF="${SCRATCH_ROOT}/banglaai.sif"

# shellcheck source=mahti_env.sh
source "${CODE_DIR}/scripts/mahti/mahti_env.sh"

export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-${HF_TOKEN:-}}"
export BANGLAAI_ALLOW_TRAIN=1
DPO_CONFIG="${BANGLAAI_DPO_CONFIG:-configs/train/dpo_banglaai_14b_mahti.yaml}"

if [[ ! -d "${CODE_DIR}" ]]; then
  echo "ERROR: CODE_DIR missing: ${CODE_DIR}" >&2
  exit 1
fi

if [[ ! -f "${CODE_DIR}/${DPO_CONFIG}" ]]; then
  echo "ERROR: DPO config not found: ${CODE_DIR}/${DPO_CONFIG}" >&2
  exit 1
fi

mkdir -p "${SCRATCH_ROOT}/logs" "${HF_HOME}" "${SCRATCH_ROOT}/checkpoints"
cd "${CODE_DIR}"

echo "=== Mahti DPO start $(date -Is) ==="
echo "Config: ${DPO_CONFIG}"
nvidia-smi || true

banglaai_exec python train/train_pref.py --config "${DPO_CONFIG}"

echo "=== Mahti DPO end $(date -Is) ==="
