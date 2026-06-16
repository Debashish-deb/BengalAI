#!/usr/bin/env bash
# Verify BanglaAI Apptainer/Singularity image imports (torch 2.2.x + pinned HF stack).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

: "${SCRATCH_ROOT:=/scratch/project_2003009/debdebas/train_model/banglaai}"
: "${SIF:=${SCRATCH_ROOT}/banglaai.sif}"

if [[ ! -f "${SIF}" ]]; then
    echo "Image not found: ${SIF}" >&2
    echo "Build first: bash scripts/mahti/build_singularity.sh" >&2
    exit 1
fi

if command -v apptainer >/dev/null 2>&1; then
    RUNTIME=apptainer
elif command -v singularity >/dev/null 2>&1; then
    RUNTIME=singularity
else
    echo "Neither apptainer nor singularity found in PATH" >&2
    exit 1
fi

# Do not inherit mahti_env SINGULARITY_BIND (scratch paths may not exist locally).
unset APPTAINER_BIND SINGULARITY_BIND APPTAINERENV_BIND SINGULARITY_BINDPATH

BIND=""
if [[ -d /scratch/project_2003009 ]]; then
    BIND="-B /scratch/project_2003009:/scratch/project_2003009"
fi

# %environment sets HF_HOME to Mahti scratch; override for local verify without that path.
HF_CACHE="${HF_HOME:-/tmp/hf_cache}"
mkdir -p "${HF_CACHE}"

echo "[verify] Runtime: ${RUNTIME}"
echo "[verify] Image:   ${SIF}"
echo "[verify] HF_HOME: ${HF_CACHE}"

"${RUNTIME}" exec ${BIND} \
    --env HF_HOME="${HF_CACHE}" \
    --env TRANSFORMERS_CACHE="${HF_CACHE}" \
    "${SIF}" python - <<'PY'
import sys

checks = [
    ("numpy", lambda m: m.__version__),
    ("torch", lambda m: m.__version__),
    ("transformers", lambda m: m.__version__),
    ("peft", lambda m: m.__version__),
    ("trl", lambda m: m.__version__),
    ("accelerate", lambda m: m.__version__),
    ("datasets", lambda m: m.__version__),
]

errors = []
for name, version_fn in checks:
    try:
        mod = __import__(name)
        print(f"OK  {name} {version_fn(mod)}")
    except Exception as exc:
        print(f"FAIL {name}: {exc}", file=sys.stderr)
        errors.append(name)

if errors:
    print(f"\nImport failures: {', '.join(errors)}", file=sys.stderr)
    print("Rebuild with torch-2.2-compatible pins in containers/banglaai.def", file=sys.stderr)
    sys.exit(1)

import numpy as np
if int(np.__version__.split(".")[0]) >= 2:
    print(f"FAIL numpy {np.__version__} (torch 2.2 needs numpy<2)", file=sys.stderr)
    sys.exit(1)

import torch
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
if major < 2 or (major == 2 and minor < 2):
    print(f"WARN torch {torch.__version__} is below 2.2.x", file=sys.stderr)
elif major > 2 or (major == 2 and minor > 3):
    print(f"WARN torch {torch.__version__} may need updated HF pins (expected 2.2.x)", file=sys.stderr)

print("All training imports OK")
PY
