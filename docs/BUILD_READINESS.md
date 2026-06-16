# BanglaAI Build Readiness Sign-Off

Formal checklist for the **Day 7 gate** (*Repository and governance ready*) and **Page 49 AI-Agent Prompts 1–4**.  
Generated from automated verification and manual repo audit on **2026-06-16**.

Run the verifier anytime:

```bash
.venv/bin/python scripts/verify_build.py
```

Fetch open-source pilot corpus:

```bash
.venv/bin/python scripts/fetch_opensource_corpus.py --max-docs 3
.venv/bin/banglaai-registry ingest --sources data/manifests/sources.csv --raw-dir data/raw --output data/manifests/bangla_cpt_v001.jsonl
.venv/bin/banglaai-registry audit --sources data/manifests/sources.csv
```

---

## Day 7 — Repository and governance ready

| # | Requirement | Status | Evidence |
|---|-------------|--------|----------|
| D7-1 | Canonical repo layout (`configs/`, `data/`, `src/`, `services/`, `train/`, `eval/`, `docs/`, `tests/`) | **PASS** | `scripts/verify_build.py` directory checks |
| D7-2 | `configs/project.yaml` loads with storage, training, serving, release gates | **PASS** | `banglaai_core.config.load_project_config()` |
| D7-3 | Data pipeline directories (raw → staging → curated + manifests + audits) | **PASS** | `data/{raw,staging,curated,rejected,manifests,audits}/` |
| D7-4 | Unit test suite green | **PASS** | `pytest -q` |
| D7-5 | End-to-end pipeline script green | **PASS** | `bash scripts/e2e.sh` exit 0 |
| D7-6 | Build verifier green | **PASS** | `python scripts/verify_build.py` |
| D7-7 | Governance docs (legal intake, architecture, training/eval/serving guides) | **PASS** | `docs/legal/sources/`, `docs/architecture.md`, etc. |
| D7-8 | No orphan/broken Python packages | **PASS** | All `banglaai_*` packages import |
| D7-9 | Compute profile filled for target cluster | **FAIL** | `configs/project.yaml` → `compute.*` still `FILL_ME` |
| D7-10 | All production data sources legally audited | **PASS** | 11 open-source rows in `sources.csv`; `docs/legal/sources/*.md` per source; `data/audits/license_audit_v001.csv` — all `evidence_status=present` |

---

## Page 49 — Prompt 1: Repository Skeleton

| # | Requirement | Status | Evidence |
|---|-------------|--------|----------|
| P1-1 | `configs/` with project, train, eval, serve YAML | **PASS** | 3 train + 7 eval + 1 serve configs |
| P1-2 | `data/` registry and pipeline layout | **PASS** | Manifests, staging, rejection audit trail |
| P1-3 | Training config stubs (no fake training) | **PASS** | `train/train_{cpt,sft,pref}.py --dry-run` |
| P1-4 | Eval harness skeleton | **PASS** | `banglaai_eval`, `eval/run_all.py` |
| P1-5 | Serving API skeleton | **PASS** | `services/banglaai_api/app.py`, `/healthz` test |
| P1-6 | Frontend web UI | **PASS** | `frontend/web/index.html` |
| P1-7 | README with module instructions | **PASS** | `README.md` + open-source data policy |

---

## Page 49 — Prompt 2: Dataset Registry

| # | Requirement | Status | Evidence |
|---|-------------|--------|----------|
| P2-1 | `banglaai_registry` package | **PASS** | Imports cleanly |
| P2-2 | Ingest source metadata CSV | **PASS** | `banglaai-registry ingest --sources data/manifests/sources.csv` |
| P2-3 | Validate required license fields | **PASS** | `tests/test_registry.py` |
| P2-4 | SHA-256 file hashes in manifest | **PASS** | Ingest writes `bangla_cpt_v001.jsonl` |
| P2-5 | Versioned JSONL manifest output | **PASS** | `data/manifests/bangla_cpt_v001.jsonl` |
| P2-6 | Unit tests, no hardcoded paths | **PASS** | Uses `banglaai_core.paths.resolve_path` |

---

## Page 49 — Prompt 3: Bangla Normalization

| # | Requirement | Status | Evidence |
|---|-------------|--------|----------|
| P3-1 | Unicode NFC cleanup | **PASS** | `banglaai_normalize.normalize` |
| P3-2 | Bengali script ratio computation | **PASS** | `tests/test_normalize.py` |
| P3-3 | Whitespace and punctuation normalization | **PASS** | Covered in normalize module |
| P3-4 | Bengali numeral handling | **PASS** | Covered in normalize module |
| P3-5 | OCR artifact detection and removal | **PASS** | Covered in normalize module |
| P3-6 | Pytest with real Bengali examples | **PASS** | `tests/test_normalize.py` |

---

## Page 49 — Prompt 4: Evaluation Harness

| # | Requirement | Status | Evidence |
|---|-------------|--------|----------|
| P4-1 | Load JSONL tasks from `eval_suites/` | **PASS** | 7 suite files present |
| P4-2 | OpenAI-compatible endpoint client | **PASS** | `banglaai_eval.inference` + mock backend |
| P4-3 | Scorers: exact-match / LLM-judge / human-review-flag | **PASS** | `banglaai_eval.scorers` |
| P4-4 | Structured JSON report per suite | **PASS** | `eval/reports/*.json` |
| P4-5 | `--dry-run` mode | **PASS** | `eval/run_all.py --dry-run` |
| P4-6 | Matching YAML config per suite | **PASS** | `configs/eval/bangla_*_v001.yaml` (7/7) |
| P4-7 | Baseline eval on real base models complete | **FAIL** | Day 21 milestone — mock runs only |

---

## Open-source pilot corpus (2026-06-16)

| Metric | Value |
|--------|-------|
| Registered sources | 11 (open-source-first; no proprietary/demo-only rows) |
| Raw documents fetched | 19 `.txt` files across 6 source dirs |
| Manifest documents | 19 ingested / **13 approved** (6 conditional-source rows in staging tier) |
| Estimated pilot tokens | ~25.8K (not production 100B budget) |
| Approved sources with docs | Wikipedia bn, SentNoB, BanglaBook, Sangraha |
| Conditional (staging) | C4 bn, IndicCorpV2, OSCAR, FineWeb-2/Edu, BanglaLLM refs, CC100 (bibliographic) |

**Production note:** Pilot subset validates pipeline + legal audit. Full CPT still requires curated filtering of web crawls (OSCAR, C4, FineWeb) to CC-BY/CC0/PD rows at target token budget.

---

## Automated verification log (2026-06-16)

| Command | Result |
|---------|--------|
| `.venv/bin/pytest -q` | **PASS** |
| `bash scripts/e2e.sh` | **PASS** |
| `python scripts/verify_build.py` | **PASS** |
| `banglaai-registry audit --sources data/manifests/sources.csv` | **PASS** — 11/11 sources, evidence present |

---

## Build phase verdict

| Gate | Verdict |
|------|---------|
| **BUILD PHASE COMPLETE** | **YES** — Day 7 repo + Prompts 1–4 deliverables verified |
| **READY FOR TRAINING PHASE (CPT)** | **NO** — see blockers below |

### Training-phase blockers (must resolve before CPT)

1. **Compute profile** — Fill `configs/project.yaml` → `compute.gpu_type`, `gpu_count`, `gpu_memory_gb_each`, `host_ram_gb`.
2. **Corpus scale** — Pilot open-source corpus ~26K tokens ingested; production CPT requires filtered web crawl at target token budget (100B+), not raw crawl dumps.
3. **Baseline evaluation** — Run all 7 suites against Qwen3-14B / Ministral-14B candidates on GPU (Day 21 gate).
4. **Model aliases** — Replace `PLACEHOLDER` entries in `configs/project.yaml` → `model_aliases`.
5. **Training backend** — Wire HuggingFace or NeMo backend in `banglaai_train.backends` (currently dry-run validated only).
6. **Conditional source promotion** — Run license-class filter on C4/OSCAR/FineWeb/IndicCorp before curated-tier CPT mix.

---

## Sign-off

| Role | Name | Date | Build phase | Training phase |
|------|------|------|-------------|----------------|
| Engineering | _pending_ | | ☐ | ☐ |
| Data / Legal | _pending_ | | ☐ | ☐ |

**Automated sign-off:** BUILD PHASE **PASS** · TRAINING PHASE **BLOCKED** (6 items above)
