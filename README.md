# BanglaAI

Bangla-first AI model family — conversation, tutoring, writing, summarization, translation, reasoning, and TTS integration.

End-to-end platform aligned with **BanglaAI Master Plan v2** (Pages 1–50).

## Architecture

```
configs/                 Canonical YAML (project, train, eval, serve)
data/                    raw → staging → curated + manifests + audits
src/
  banglaai_core/         Paths, config loader, experiment tracking
  banglaai_registry/     Source CSV, provenance, manifest JSONL
  banglaai_normalize/    Unicode NFC, script ratio, OCR cleanup
  banglaai_pipeline/     Lang ID, dedup, quality, PII, ingest
  banglaai_tokenizer/    Fertility analysis (Page 22)
  banglaai_eval/         Suite runner, scorers, inference client
  banglaai_train/        CPT / SFT / DPO runners + run metadata
  banglaai_services/     Router, safety, inference backends
services/
  banglaai_api/          OpenAI-compatible API + web UI
  banglaai_eval_worker/  Batch eval runner
  banglaai_dashboard/    Eval report aggregator
frontend/web/            Bangla chat UI (Page 43)
eval_suites/             7 benchmark suites (Page 35)
train/                   Training entrypoints
scripts/e2e.sh           Full local pipeline demo
```

## Quick start

```bash
cd /home/debdeba/Documents/peronsal
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,serve]"
pytest
bash scripts/e2e.sh
python scripts/verify_build.py
```

### Start API + web UI

```bash
uvicorn services.banglaai_api.app:app --host 0.0.0.0 --port 8080
# Open http://localhost:8080/app/index.html
```

Set `BANGLAAI_VLLM_URL=http://localhost:8000/v1` to proxy to a real vLLM backend.

## Data policy (open-source-first)

BanglaAI follows a **phased data strategy** ([`docs/DATA_STRATEGY.md`](docs/DATA_STRATEGY.md)): **Phase A (now)** uses only openly licensed sources in `data/manifests/sources.csv` with legal intake under `docs/legal/sources/`; pilot subsets are fetched via `scripts/fetch_opensource_corpus.py`. **Phase B/C (later)** add curated quality SFT/preference data and a separate voice/TTS pipeline — neither blocks current CPT pilot work.

## End-to-end flow

1. **Register sources** → `data/manifests/sources.csv`
2. **Ingest raw text** → `banglaai-registry ingest ...`
3. **Analyze tokenizer** → `banglaai_tokenizer.fertility.analyze_corpus()`
4. **Baseline eval** → `python eval/run_all.py --suite bangla_core_v001 --use-mock`
5. **Train (GPU)** → `python train/train_cpt.py --config ... --dry-run` then wire NeMo/TRL
6. **Serve** → vLLM + `services/banglaai_api`

## What's implemented vs GPU-dependent

| Component | Status |
|-----------|--------|
| Data registry + ingest pipeline | ✅ Working |
| Normalization, lang ID, dedup, PII | ✅ Working |
| 7 eval suites + mock/live inference | ✅ Working |
| Experiment tracking (`runs/`) | ✅ Working |
| API + safety + router + web UI | ✅ Working |
| CPT / SFT / DPO training | ⚙️ Config + dry-run (needs GPU backend) |
| vLLM production serving | ⚙️ Config ready (needs checkpoint) |
| Native Track B foundation model | 📋 Roadmap Q3–Q4 |

## Build phase complete → Training phase

The **build phase** (Day 7 / Page 49 Prompts 1–4) is complete when all three gates pass:

```bash
.venv/bin/pytest -q
bash scripts/e2e.sh
.venv/bin/python scripts/verify_build.py   # must print BUILD VERIFICATION: PASSED
```

See [`docs/BUILD_READINESS.md`](docs/BUILD_READINESS.md) for the full PASS/FAIL checklist.

### Gates before CPT (training phase)

Do **not** start continual pre-training until every item below is done:

| Gate | Command / artifact | Status |
|------|-------------------|--------|
| Build verifier green | `python scripts/verify_build.py` | Required |
| Compute profile filled | `configs/project.yaml` → `compute.*` | Required |
| Legal audit complete | `banglaai-registry audit --sources data/manifests/sources.csv` + `docs/legal/sources/` | Required |
| Curated corpus at scale | `data/manifests/bangla_cpt_v001.jsonl` — **pilot open-source subset ingested**; production CPT needs filtered web crawl at token budget (Phase B) | Required for pilot |
| Baseline eval on base models | All 7 suites vs Qwen3-14B / Ministral-14B | Required (Day 21) |
| Tokenizer fertility reviewed | `banglaai_tokenizer.fertility.analyze_corpus()` | Required |
| Training backend wired | `banglaai_train.backends` (HF or NeMo) | Required |
| CPT dry-run on target GPU | `python train/train_cpt.py --config configs/train/cpt_qwen14b_v001.yaml --dry-run` | Required |

Training configs (dry-run validated):

- CPT: `configs/train/cpt_qwen14b_v001.yaml`
- SFT: `configs/train/sft_banglaai_14b_v001.yaml`
- DPO: `configs/train/dpo_banglaai_14b_v001.yaml`

## Master plan milestones

| Day | Milestone | Status |
|-----|-----------|--------|
| 7 | Repo + governance | ✅ |
| 21 | Baseline eval report | 🔜 Run with base models |
| 35 | CPT pilot | 🔜 Needs GPU |
| 50 | SFT candidate | 🔜 Needs instruction data scale |
| 75 | Staging API | ✅ Skeleton live |
| 90 | Closed beta | 🔜 After training + human eval |

## License

Apache-2.0 for project code. Training data uses per-source open licenses (CC BY-SA, CC BY, ODCD Permissive, etc.) — see `data/manifests/sources.csv` and `docs/legal/sources/`.
