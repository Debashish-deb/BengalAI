#!/usr/bin/env bash
# Bootstrap BanglaAI on CSC Mahti — Singularity/Apptainer only (no conda/venv).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=mahti_env.sh
source "${SCRIPT_DIR}/mahti_env.sh"

SYNC_SOURCE="${BANGLAAI_SYNC_SOURCE:-}"
MAX_DOCS="${BANGLAAI_FETCH_MAX_DOCS:-100}"
SKIP_BUILD="${BANGLAAI_SKIP_BUILD:-0}"

mkdir -p \
    "${SCRATCH_ROOT}/data/raw" \
    "${SCRATCH_ROOT}/data/curated" \
    "${SCRATCH_ROOT}/data/staging" \
    "${SCRATCH_ROOT}/checkpoints" \
    "${SCRATCH_ROOT}/manifests" \
    "${SCRATCH_ROOT}/logs" \
    "${HF_HOME}" \
    "${TORCH_HOME}"

if [[ -n "${SYNC_SOURCE}" ]]; then
    echo "[setup] rsync from ${SYNC_SOURCE} -> ${CODE_DIR}"
    rsync -avz --delete \
        --exclude '.venv/' \
        --exclude '.git/' \
        --exclude '__pycache__/' \
        --exclude '*.pyc' \
        --exclude '.pytest_cache/' \
        --exclude 'checkpoints/' \
        --exclude 'data/raw/' \
        "${SYNC_SOURCE}/" "${CODE_DIR}/"
fi

if [[ ! -f "${SIF}" ]]; then
    if [[ "${SKIP_BUILD}" == "1" ]]; then
        echo "Missing container image: ${SIF} (set BANGLAAI_SKIP_BUILD=0 to build)" >&2
        exit 1
    fi
    echo "[setup] Building container (login node)..."
    bash "${SCRIPT_DIR}/build_singularity.sh"
else
    echo "[setup] Container OK: ${SIF}"
fi

echo "[setup] Verify imports inside container"
bash "${CODE_DIR}/containers/verify_image.sh"

echo "[setup] Fetch open-source corpus (login node; use srun for large pulls)"
banglaai_exec python "${CODE_DIR}/scripts/fetch_opensource_corpus.py" \
    --max-docs "${MAX_DOCS}" \
    --ingest || echo "[setup] Corpus fetch skipped or partial (check network/HF_TOKEN)"

echo "[setup] CPT dry-run inside container"
export BANGLAAI_ALLOW_TRAIN=0
PILOT_CONFIG="${BANGLAAI_CPT_CONFIG:-configs/train/cpt_pilot_mahti.yaml}"
banglaai_exec python "${CODE_DIR}/train/train_cpt.py" \
    --config "${CODE_DIR}/${PILOT_CONFIG}" \
    --dry-run

cat <<EOF

[setup] Done.
  Image:  ${SIF}
  Code:   ${CODE_DIR}
  Submit: sbatch ${CODE_DIR}/scripts/mahti/submit_cpt.slurm

Sync from laptop (optional):
  BANGLAAI_SYNC_SOURCE=/path/to/peronsal bash ${SCRIPT_DIR}/setup_mahti.sh

Large corpus fetch on compute node:
  srun --account=${ACCOUNT} --partition=gputest --time=00:30:00 --gres=gpu:a100:1 --mem=32G \\
    bash -lc 'source ${SCRIPT_DIR}/mahti_env.sh && banglaai_exec python scripts/fetch_opensource_corpus.py --max-docs 5000 --ingest'
EOF
