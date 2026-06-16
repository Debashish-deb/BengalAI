#!/usr/bin/env bash
# Alternative: extend CSC pre-built PyTorch SIF with BanglaAI Python deps.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=mahti_env.sh
source "${SCRIPT_DIR}/mahti_env.sh"

CSC_SIF="${MAHTI_PYTORCH_SIF:-/appl/soft/ai/singularity/images/pytorch_2.2.1_csc_fix1.sif}"
BUILD_DIR="${SCRATCH_ROOT}/.build"
SANDBOX="${BUILD_DIR}/banglaai_sandbox"
EXT_DEF="${BUILD_DIR}/banglaai_from_csc.def"
TMP_SIF="${BUILD_DIR}/banglaai_from_csc_${USER}.sif"

BUILD_TMP="${SCRATCH_ROOT}/.build/apptainer_tmp"

if [[ ! -f "${CSC_SIF}" ]]; then
    echo "CSC PyTorch image not found: ${CSC_SIF}" >&2
    echo "Use build_singularity.sh (Docker bootstrap) instead." >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}" "${BUILD_TMP}"

export APPTAINER_TMPDIR="${BUILD_TMP}"
export SINGULARITY_TMPDIR="${BUILD_TMP}"
export TMPDIR="${BUILD_TMP}"
echo "[pull] Temp dir: ${BUILD_TMP}"

cat > "${EXT_DEF}" <<EOF
Bootstrap: localimage
From: ${CSC_SIF}

%labels
    Author BanglaAI Team
    Base CSC pytorch_2.2.1_csc_fix1.sif

%environment
    export BANGLAAI_ROOT=/scratch/project_2003009/debdebas/train_model/banglaai/code
    export PYTHONPATH="\${BANGLAAI_ROOT}/src:\${PYTHONPATH:-}"
    export HF_HOME=/scratch/project_2003009/debdebas/train_model/banglaai/.cache/huggingface
    export TRANSFORMERS_CACHE="\${HF_HOME}"

%post
    python -m pip install --no-cache-dir -U pip wheel setuptools
    python -m pip install --no-cache-dir \\
        "numpy>=1.24,<2.0" \\
        "pyyaml>=6.0" "httpx>=0.27" "fastapi>=0.115" "uvicorn[standard]>=0.32" \\
        "transformers>=4.40.0,<4.46.0" "peft>=0.10.0,<0.13.0" "trl>=0.8.0,<0.11.0" \\
        "accelerate>=0.30,<0.35" "datasets>=2.19,<3.1" \\
        "sentencepiece>=0.2" "safetensors>=0.4"

%runscript
    exec "\$@"
EOF

RUNTIME="$(container_cmd)"
echo "[pull] Extending ${CSC_SIF} -> ${SIF}"

# mahti_env.sh exports SINGULARITY_BIND for runtime exec; inherited binds break apptainer build %post
unset APPTAINER_BIND SINGULARITY_BIND APPTAINERENV_BIND SINGULARITY_BINDPATH

set +e
"${RUNTIME}" build --fakeroot "${TMP_SIF}" "${EXT_DEF}"
status=$?
set -e

if [[ ${status} -ne 0 ]]; then
    echo "[pull] --fakeroot failed; retrying without fakeroot..."
    "${RUNTIME}" build "${TMP_SIF}" "${EXT_DEF}"
fi

mv -f "${TMP_SIF}" "${SIF}"
rm -rf "${SANDBOX}"
echo "[pull] Done: ${SIF}"
