# BanglaAI Data Strategy — Phased Corpus Plan

This document defines how BanglaAI builds training corpora **now** (open-source pilot) versus **later** (quality and voice). It aligns with Master Plan Page 39: text LLM training and acoustic/TTS training stay on separate pipelines.

---

## Phase A — Open-source pilot (now)

**Goal:** Unblock CPT/SFT **seed** corpora and pipeline validation without proprietary data or voice assets.

| Aspect | Policy |
|--------|--------|
| **Sources** | Only rows in `data/manifests/sources.csv` with `license_status` ∈ {`approved`, `conditional`} and evidence under `docs/legal/sources/` |
| **Scale** | Pilot subsets via `scripts/fetch_opensource_corpus.py --max-docs N` — **not** the 100B-token production budget |
| **Approved OS examples** | Wikipedia bn, Bengali.AI HF sets, AI4Bharat Sangraha, CC100/mC4 Bengali, self-authored CC BY packs |
| **Conditional OS examples** | OSCAR, IndicCorp, FineWeb/FineWeb-edu — **staging only** until per-page or CC-BY filtering |
| **CPT / SFT use** | Approved → curated manifest; conditional → staging for dedup/quality experiments only |
| **Fetch + ingest** | `fetch_opensource_corpus.py` → `data/raw/<source_id>/` → `banglaai-registry ingest` → `data/manifests/bangla_cpt_v001.jsonl` |
| **Voice / TTS** | **Out of scope** — no voice rows in Phase A manifests |

**Honest scale statement:** Phase A proves registry, legal audit, normalization, dedup, and manifest generation. Production CPT at target token budget requires Phase B filtering and scale-up.

---

## Phase B — Quality training (later)

**Goal:** Curated, human-reviewed instruction and preference data for SFT/DPO at production quality.

| Aspect | Policy |
|--------|--------|
| **Sources** | Licensed or contracted corpora; human-written SFT; preference pairs at scale |
| **Web crawls** | Promote OSCAR/IndicCorp/FineWeb rows only after automated license-class tagging + counsel sign-off |
| **SFT / DPO** | Primary focus of Phase B — separate manifests from CPT (`bangla_sft_*`, `bangla_pref_*`) |
| **Legal** | Per-source contracts in `docs/legal/contracts/`; `license_status: approved` before curated tier |

Phase B does **not** block Phase A pipeline work or CPT **pilot** runs on open-source seed data.

---

## Phase C — Voice / TTS (later)

**Goal:** Acoustic models and TTS integration per Master Plan Page 39.

| Aspect | Policy |
|--------|--------|
| **Pipeline** | Separate from text LLM — dedicated raw/staging/curated roots and manifests (not in current CPT CSV) |
| **Data** | Recorded speech, transcripts, phoneme alignments — sourced and audited independently |
| **Config** | `configs/project.yaml` → `voice_pipeline: deferred` until Phase C kickoff |

Voice data is **not** a build-phase or CPT-pilot blocker.

---

## Source tiers (registry)

| `license_status` | Meaning |
|------------------|---------|
| **approved** | License + evidence on file; eligible for curated manifest after quality filters |
| **conditional** | Allowed in `staging` only until filtering or legal review completes |
| **rejected** | Excluded from fetch and ingest |

---

## Commands (Phase A)

```bash
# Expand catalog (already in repo)
cat data/manifests/sources.csv

# Fetch pilot subsets (network required)
.venv/bin/python scripts/fetch_opensource_corpus.py --max-docs 5

# Ingest to versioned manifest
.venv/bin/banglaai-registry ingest \
  --sources data/manifests/sources.csv \
  --raw-dir data/raw \
  --output data/manifests/bangla_cpt_v001.jsonl \
  --manifest-version v001

# License audit trail
.venv/bin/banglaai-registry audit --sources data/manifests/sources.csv
```

---

## Sign-off alignment

| Gate | Phase A expectation |
|------|---------------------|
| D7-10 Legal audit | Every `sources.csv` row has `docs/legal/sources/` intake |
| Corpus blocker | Pilot open-source corpus ingested (honest token count in manifest stats) |
| Voice / quality | Explicitly deferred to Phase B/C — not build blockers |

See [`BUILD_READINESS.md`](BUILD_READINESS.md) for PASS/FAIL checklist and training-phase verdict.
