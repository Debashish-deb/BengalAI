# BanglaAI eval dashboard (Page 41)

```bash
python services/banglaai_dashboard/run.py --port 8090
python services/banglaai_dashboard/run.py --json
```

- HTML dashboard: `http://127.0.0.1:8090/`
- Human review UI (standalone): `http://127.0.0.1:8090/review/index.html`

When the main API is running, prefer:

- Dashboard data: `GET /v1/eval/reports`
- Human review: `http://127.0.0.1:8080/review/index.html`
