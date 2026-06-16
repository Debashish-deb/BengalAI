#!/usr/bin/env bash
# Shared Mahti paths and Singularity helpers (source from setup/SLURM scripts).
set -euo pipefail

: "${SCRATCH_ROOT:=/scratch/project_2003009/debdebas/train_model/banglaai}"
: "${CODE_DIR:=${SCRATCH_ROOT}/code}"
: "${SIF:=${SCRATCH_ROOT}/banglaai.sif}"
: "${MAHTI_PYTORCH_SIF:=/appl/soft/ai/singularity/images/pytorch_2.2.1_csc_fix1.sif}"
: "${ACCOUNT:=project_2003009}"
: "${PARTITION:=gpumedium}"

export BANGLAAI_ROOT="${CODE_DIR}"
export BANGLAAI_COMPUTE_PROFILE="${CODE_DIR}/configs/project.mahti.yaml"
export BANGLAAI_SCRATCH_ROOT="${SCRATCH_ROOT}"
export HF_HOME="${SCRATCH_ROOT}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"
export TORCH_HOME="${SCRATCH_ROOT}/.cache/torch"
export WANDB_DIR="${SCRATCH_ROOT}/logs/wandb"
# Compute nodes mount /users read-only; redirect HOME and DS/Triton caches to scratch.
: "${MAHTI_CONTAINER_HOME:=${SCRATCH_ROOT}/.home}"
export XDG_CACHE_HOME="${SCRATCH_ROOT}/.cache"
export TRITON_CACHE_DIR="${SCRATCH_ROOT}/.cache/triton"
export DEEPSPEED_CACHE="${SCRATCH_ROOT}/.cache/deepspeed"
mkdir -p "${MAHTI_CONTAINER_HOME}" "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${DEEPSPEED_CACHE}" 2>/dev/null || true
# Do not export PYTHONPATH here — Apptainer ignores --env PYTHONPATH when the host
# already sets it, which breaks the .pydeps overlay (transformers 4.51+ for Qwen3).

SCRATCH_BIND="/scratch/project_2003009:/scratch/project_2003009"
export SINGULARITY_BIND="${SCRATCH_BIND}"

container_cmd() {
    local runtime=singularity
    if command -v apptainer >/dev/null 2>&1; then
        runtime=apptainer
    fi
    echo "${runtime}"
}

resolve_sif() {
    if [[ -f "${SIF}" ]]; then
        echo "${SIF}"
        return
    fi
    if [[ -f "${MAHTI_PYTORCH_SIF}" ]]; then
        echo "[mahti] ${SIF} missing; using CSC PyTorch fallback: ${MAHTI_PYTORCH_SIF}" >&2
        echo "${MAHTI_PYTORCH_SIF}"
        return
    fi
    echo "No container image: ${SIF} (build with scripts/mahti/build_singularity.sh)" >&2
    return 1
}

PIP_TARGET="${SCRATCH_ROOT}/.pydeps"
DEPS_STAMP="${PIP_TARGET}/.installed_torch22_v5_qwen3"

ensure_python_deps() {
    local runtime image
    runtime="$(container_cmd)"
    image="$(resolve_sif)" || return 1
    if [[ -f "${DEPS_STAMP}" ]]; then
        return 0
    fi
    mkdir -p "${PIP_TARGET}"
    echo "[mahti] Installing Python deps into ${PIP_TARGET}" >&2
    "${runtime}" exec \
        -B "${SCRATCH_BIND}" \
        --env PIP_TARGET="${PIP_TARGET}" \
        --env PYTHONPATH="${CODE_DIR}/src:${PIP_TARGET}" \
        "${image}" \
        python -m pip install --no-cache-dir -U pip wheel setuptools
    "${runtime}" exec \
        -B "${SCRATCH_BIND}" \
        --env PIP_TARGET="${PIP_TARGET}" \
        "${image}" \
        python -m pip install --no-cache-dir --target "${PIP_TARGET}" \
            "numpy>=1.24,<2.0" \
            "pyyaml>=6.0" "httpx>=0.27" \
            "regex" "requests" "tqdm" "packaging" "filelock" \
            "huggingface-hub>=0.23,<1.0" "tokenizers>=0.19,<0.22" \
            "safetensors>=0.4" "sentencepiece>=0.2"
    # Qwen3 needs transformers>=4.51; install HF stack without pulling a new torch (container 2.2.x).
    "${runtime}" exec \
        -B "${SCRATCH_BIND}" \
        --env PIP_TARGET="${PIP_TARGET}" \
        "${image}" \
        python -m pip install --no-cache-dir --target "${PIP_TARGET}" --upgrade --force-reinstall --no-deps \
            "transformers==4.51.3" \
            "tokenizers==0.21.0" \
            "huggingface-hub==0.30.2" \
            "peft==0.12.0" \
            "trl==0.9.6" \
            "accelerate==0.34.2" \
            "datasets==2.21.0"
    touch "${DEPS_STAMP}"
}

verify_qwen3_transformers() {
    local runtime image pythonpath
    runtime="$(container_cmd)"
    image="$(resolve_sif)" || return 1
    ensure_python_deps
    pythonpath="${PIP_TARGET}:${CODE_DIR}/src"
    unset PYTHONPATH
    unset HOME
    "${runtime}" exec --nv \
        -B "${SCRATCH_BIND}" \
        --env PYTHONPATH="${pythonpath}" \
        --env HOME="${MAHTI_CONTAINER_HOME}" \
        --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
        --env TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" \
        --env DEEPSPEED_CACHE="${DEEPSPEED_CACHE}" \
        "${image}" \
        python -c "
import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
ver = transformers.__version__
path = transformers.__file__
assert ver >= '4.51', f'transformers {ver} at {path} — need >=4.51 for Qwen3'
assert 'qwen3' in CONFIG_MAPPING, f'qwen3 missing from CONFIG_MAPPING (transformers {ver} at {path})'
print(f'[mahti] Qwen3-ready transformers {ver} ({path})')
"
}

using_csc_pytorch_sif() {
    local image="$1"
    [[ "${image}" == "${MAHTI_PYTORCH_SIF}" ]]
}

banglaai_exec() {
    local runtime image pythonpath saved_pythonpath saved_home
    runtime="$(container_cmd)"
    image="$(resolve_sif)" || return 1
    ensure_python_deps
    pythonpath="${PIP_TARGET}:${CODE_DIR}/src"
    saved_pythonpath="${PYTHONPATH:-}"
    saved_home="${HOME:-}"
    unset PYTHONPATH
    unset HOME
    "${runtime}" exec --nv \
        -B "${SCRATCH_BIND}" \
        --env BANGLAAI_ROOT="${CODE_DIR}" \
        --env BANGLAAI_COMPUTE_PROFILE="${BANGLAAI_COMPUTE_PROFILE}" \
        --env BANGLAAI_SCRATCH_ROOT="${SCRATCH_ROOT}" \
        --env PYTHONPATH="${pythonpath}" \
        --env HF_HOME="${HF_HOME}" \
        --env TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}" \
        --env TORCH_HOME="${TORCH_HOME}" \
        --env WANDB_DIR="${WANDB_DIR}" \
        --env HOME="${MAHTI_CONTAINER_HOME}" \
        --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
        --env TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" \
        --env DEEPSPEED_CACHE="${DEEPSPEED_CACHE}" \
        --env HF_TOKEN="${HF_TOKEN:-}" \
        --env HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-}" \
        --env BANGLAAI_ALLOW_TRAIN="${BANGLAAI_ALLOW_TRAIN:-0}" \
        "${image}" "$@"
    if [[ -n "${saved_pythonpath}" ]]; then
        export PYTHONPATH="${saved_pythonpath}"
    fi
    if [[ -n "${saved_home}" ]]; then
        export HOME="${saved_home}"
    fi
}
