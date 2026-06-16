#!/usr/bin/env bash
# Build banglaai.sif on Mahti login node (Apptainer/Singularity).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=mahti_env.sh
source "${SCRIPT_DIR}/mahti_env.sh"

CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEF="${CODE_DIR}/containers/banglaai.def"
BUILD_DIR="${SCRATCH_ROOT}/.build"
TMP_SIF="${BUILD_DIR}/banglaai_${USER}.sif"

# Apptainer build temp under scratch (unset SINGULARITY_BIND during build).
BUILD_TMP="${SCRATCH_ROOT}/.build/apptainer_tmp"

if [[ ! -f "${DEF}" ]]; then
    echo "Missing definition file: ${DEF}" >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}" "${BUILD_TMP}" "${SCRATCH_ROOT}/logs"

export APPTAINER_TMPDIR="${BUILD_TMP}"
export SINGULARITY_TMPDIR="${BUILD_TMP}"
export TMPDIR="${BUILD_TMP}"
echo "[build] Temp dir: ${BUILD_TMP}"

unset APPTAINER_BIND SINGULARITY_BIND APPTAINERENV_BIND SINGULARITY_BINDPATH

RUNTIME="$(container_cmd)"
echo "[build] Runtime: ${RUNTIME}"
echo "[build] Definition: ${DEF}"
echo "[build] Output: ${SIF}"
echo "[build] Build on login node only (do not run on compute nodes)."

cd "${CODE_DIR}"

if [[ -f "${SIF}" ]]; then
    echo "[build] Existing image found; rebuild will overwrite after success."
fi

# mahti_env.sh exports SINGULARITY_BIND for runtime exec; inherited binds break apptainer build %post
unset APPTAINER_BIND SINGULARITY_BIND APPTAINERENV_BIND SINGULARITY_BINDPATH

set +e
"${RUNTIME}" build --fakeroot "${TMP_SIF}" "${DEF}"
status=$?
set -e

if [[ ${status} -ne 0 ]]; then
    echo "[build] --fakeroot failed (${status}); retrying without fakeroot..."
    "${RUNTIME}" build "${TMP_SIF}" "${DEF}"
fi

mv -f "${TMP_SIF}" "${SIF}"
echo "[build] Done: ${SIF}"
"${RUNTIME}" inspect "${SIF}" | head -20
