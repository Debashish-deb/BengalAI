#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
PY=".venv/bin/python"
PIP=".venv/bin/pip"

echo "== BanglaAI end-to-end pipeline =="

echo "[1/7] Install"
"$PIP" install -e ".[dev,serve]" -q

echo "[2/7] Tests"
.venv/bin/pytest -q

echo "[3/7] Ingest sample raw data"
.venv/bin/banglaai-registry ingest \
  --sources data/manifests/sources.csv \
  --raw-dir data/raw \
  --output data/manifests/bangla_cpt_v001.jsonl \
  --manifest-version v001

echo "[4/7] Tokenizer fertility"
"$PY" - <<'PY'
from banglaai_tokenizer.fertility import analyze_corpus
report = analyze_corpus()
print(f"Fertility={report.fertility} recommendation={report.recommendation}")
PY

echo "[5/7] Eval suites (mock, all 7)"
"$PY" services/banglaai_eval_worker/run.py \
  --suite bangla_core_v001 \
  --suite bangla_math_v001 \
  --suite bangla_translation_v001 \
  --suite bangla_news_style_v001 \
  --suite bangla_tutor_v001 \
  --suite bangla_safety_v001 \
  --suite bangla_hallucination_v001 \
  --use-mock

echo "[6/7] Voice prep (droid assets → TTS-ready chunks)"
if [[ ! -d external/droid-news-server/tools/tts_training/outputs ]]; then
  echo "Cloning droid-news-server for TTS JSON assets..." >&2
  git clone --depth 1 https://github.com/Debashish-deb/droid-news-server.git external/droid-news-server
fi
"$PY" scripts/voice_prepare.py --readiness
"$PY" scripts/voice_prepare.py "আজ ঢাকায় বৃষ্টি হচ্ছে।"
API_PORT="${BANGLAAI_API_PORT:-8080}"
if curl -sf "http://127.0.0.1:${API_PORT}/healthz" >/dev/null 2>&1; then
  echo "Voice API smoke (server already on :${API_PORT})"
  curl -sf "http://127.0.0.1:${API_PORT}/v1/voice/readiness" | "$PY" -c "import json,sys; json.load(sys.stdin); print('readiness OK')"
  curl -sf -X POST "http://127.0.0.1:${API_PORT}/v1/voice/prepare" \
    -H 'Content-Type: application/json' \
    -d '{"text":"আজ ঢাকায় বৃষ্টি হচ্ছে।"}' \
    | "$PY" -c "import json,sys; p=json.load(sys.stdin); assert p.get('ready') and p.get('chunks'); print('prepare OK')"
else
  echo "Voice API smoke skipped (no server on :${API_PORT}; start with: bash scripts/serve_api.sh)" >&2
fi

echo "[7/7] Training dry-runs"
"$PY" train/train_cpt.py --config configs/train/cpt_qwen14b_v001.yaml --dry-run
"$PY" train/train_sft.py --config configs/train/sft_banglaai_14b_v001.yaml --dry-run
"$PY" train/train_pref.py --config configs/train/dpo_banglaai_14b_v001.yaml --dry-run

echo "Done. Start API: ./scripts/serve_api.sh"
echo "Voice: curl -s http://127.0.0.1:8080/v1/voice/readiness | jq ."
