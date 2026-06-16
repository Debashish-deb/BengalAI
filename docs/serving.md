# Serving guide

## Quick start (local)

```bash
pip install -e ".[dev,serve]"
bash scripts/serve_api.sh
# default port 8080 (configs/project.yaml serving.port; configs/voice.yaml api.port)
curl -s http://127.0.0.1:8080/v1/voice/readiness | jq .
```

Voice routes register only when `configs/voice.yaml` → `api.enabled: true`. Restart uvicorn after changing that file.

## API skeleton

`services/banglaai_api/app.py` exposes OpenAI-compatible endpoints:

- `POST /v1/chat/completions`
- `GET /v1/models`
- `GET /v1/voice/readiness` — droid asset / repo status (when voice API enabled)
- `POST /v1/voice/prepare` — normalize + chunk Bengali text for TTS
- `GET /healthz`
- `GET /metrics`

## Production deployment

1. Train and export checkpoint to SafeTensors
2. Deploy with vLLM using `configs/serve/vllm_banglaai_14b.yaml`
3. Point API skeleton at vLLM backend (replace PLACEHOLDER responses)
4. Separate environments: dev · staging · production · eval

## Model aliases

| Alias | Purpose |
|-------|---------|
| `banglaai-chat-latest` | General assistant |
| `banglaai-chat-safe` | Safety-tuned variant |
| `banglaai-news-script` | TTS-ready anchor register (auto voice prep in API when enabled) |
| `banglaai-tutor` | Educational step-by-step style |

Never log prompt content without explicit user consent and documented retention policy.
