#!/usr/bin/env bash
# Start BanglaAI FastAPI (voice routes at /v1/voice/* when api.enabled in configs/voice.yaml).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  echo "Missing .venv — run: python3 -m venv .venv && .venv/bin/pip install -e '.[dev,serve]'" >&2
  exit 1
fi

PY="$ROOT/.venv/bin/python"
if ! "$PY" -c "import fastapi, uvicorn" 2>/dev/null; then
  echo "Installing serve dependencies..." >&2
  "$ROOT/.venv/bin/pip" install -e ".[serve]" -q
fi

HOST="${BANGLAAI_API_HOST:-0.0.0.0}"
PORT="${BANGLAAI_API_PORT:-$("$PY" -c "
import yaml
from pathlib import Path
root = Path('.')
project = yaml.safe_load((root / 'configs/project.yaml').read_text(encoding='utf-8'))
voice = yaml.safe_load((root / 'configs/voice.yaml').read_text(encoding='utf-8'))
print(
    voice.get('api', {}).get('port')
    or project.get('serving', {}).get('port')
    or 8080
)
")}"

echo "BanglaAI API → http://${HOST}:${PORT}" >&2
echo "Voice readiness: curl -s http://127.0.0.1:${PORT}/v1/voice/readiness | jq ." >&2
exec "$ROOT/.venv/bin/uvicorn" services.banglaai_api.app:app --host "$HOST" --port "$PORT"
