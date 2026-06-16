# BanglaAI ↔ droid-news-server Voice Integration

This document describes how BanglaAI (text LLM) and the Bengali TTS work in [droid-news-server](https://github.com/Debashish-deb/droid-news-server) fit together, and how to develop both in parallel without blocking Phase A/B training.

**Status:** complete integration (Phase C). `configs/voice.yaml` enables `/v1/voice/*` API endpoints; `banglaai_services.voice` runs the full Python port of droid TTS knowledge (lexicon, pronunciation rules, fluency pauses, chunking policy v2).

---

## Executive summary

| System | Role today | Stack |
|--------|------------|-------|
| **BanglaAI** | Bengali text generation (CPT/SFT/DPO, chat API) | Python, FastAPI, vLLM |
| **droid-news-server** | Bengali news reading + TTS playback | Flutter/Dart, `flutter_tts`, rule-based JSON assets |

These are **separate pipelines** by design ([`DATA_STRATEGY.md`](DATA_STRATEGY.md) Phase C). BanglaAI produces text; droid-news-server prepares and speaks it on-device. There is **no shared HTTP TTS server** in droid-news-server today despite the repo name.

---

## droid-news-server TTS — what it actually is

### Not neural end-to-end TTS (yet)

The maintained training path (`tools/tts_training/`) trains **text-preparation assets**, not a Google-class neural vocoder:

- Phoneme guide, phonetic lexicon, pronunciation rules
- Fluency / pause / chunking policies for news-style delivery
- Code-mixed English → Bangla approximations

Runtime synthesis uses **Android/iOS system TTS** via `flutter_tts`, enhanced by those JSON rules. A future VITS/FastSpeech2 path is documented in `tools/tts_training/README.md` but `model_training/` is not present in the current clone.

### Architecture (runtime)

```
Article / LLM text
  → TextCleaner (boilerplate removal)
  → BanglaTtsNormalizer (digits, dates, currency, acronyms, code-mix)
  → ChunkEngine / BanglaProsodyChunker (sentence + pause boundaries)
  → BanglaPronunciationEngine + BanglaPhoneticDictionary (lexicon lookup)
  → FlutterTtsEngine (system TTS speak)
  → Audio cache + playback (just_audio, audio_service)
```

Key Dart locations (under `external/droid-news-server/`):

| Component | Path |
|-----------|------|
| Orchestrator | `lib/core/tts/services/pipeline_orchestrator.dart` |
| TTS manager | `lib/core/tts/services/tts_manager.dart` |
| System engine | `lib/core/tts/data/engines/flutter_tts_engine.dart` |
| Pronunciation | `lib/core/tts/shared/bangla_pronunciation_engine.dart` |
| Normalizer | `lib/core/tts/shared/bangla_tts_normalizer.dart` |

### Training / asset pipeline (offline)

```bash
cd external/droid-news-server
python3 tools/tts_training/scripts/run_bangla_tts_training_pipeline.py \
  --output tools/tts_training/outputs
```

Exports JSON under `tools/tts_training/outputs/` and copies to `assets/tts/` for the Flutter app.

### License (important)

| Part | License |
|------|---------|
| Flutter app (BD News Reader) | **Proprietary** — AppCraftr |
| `tools/tts_training/` pipeline | MIT (per training README) |
| Exported JSON dictionaries | MIT for use in app |

Do not copy proprietary Flutter app code into BanglaAI without a license agreement. **JSON assets and MIT training scripts** are the safe integration surface.

---

## BanglaAI voice state today

| Area | Status |
|------|--------|
| `configs/voice.yaml` | `voice_pipeline: active`, full pipeline flags + glossary paths |
| `services/banglaai_api` | Chat + rich voice prep (`/v1/voice/readiness`, `/v1/voice/prepare`) |
| `banglaai_services.voice` | Full prep: normalize → pronunciation → lexicon → fluency pauses → chunk |
| `banglaai-news-script` alias | LLM writing style + TTS fluency constraints in system prompt |

Neural TTS training data (recorded speech, alignments) is explicitly out of scope for Phase A manifests.

---

## Recommended integration architecture

### Principle: shared contract, separate runtimes

```mermaid
flowchart TB
  subgraph banglaai [BanglaAI repo]
    API[banglaai_api]
    LLM[vLLM / checkpoints]
    VoiceAdapter[banglaai_services.voice]
    VoiceCfg[configs/voice.yaml]
    API --> LLM
    API --> VoiceAdapter
    VoiceCfg --> VoiceAdapter
  end

  subgraph droid [droid-news-server external]
    Train[tools/tts_training Python]
    Assets[JSON lexicon / prosody]
    Flutter[Flutter TTS runtime]
    Train --> Assets
    Assets --> Flutter
  end

  VoiceAdapter -.->|asset paths| Assets
  LLM -->|banglaai-news-script text| VoiceAdapter
  VoiceAdapter -->|prepared text + chunks| Flutter
```

### Development modes

| Mode | When to use | How |
|------|-------------|-----|
| **A. Asset sync** | Now — quick wins | Run droid training pipeline; BanglaAI reads JSON via `banglaai_services.voice` |
| **B. Git submodule** | Ongoing dual dev | `external/droid-news-server` as submodule; pin commits |
| **C. Text API only** | Web/backend without Flutter | Add `POST /v1/voice/prepare` in BanglaAI; port normalizer to Python or call subprocess |
| **D. Neural TTS service** | Phase C production | Separate GPU service (VITS/coqui); BanglaAI returns text + optional audio URL |

**Recommended for dual development today:** **A + B** — keep repos separate, share JSON assets and the `banglaai-news-script` LLM mode as the text contract.

### End-to-end flow (wired)

1. Client calls BanglaAI `POST /v1/chat/completions` with `response_mode: news_script` (or model alias `banglaai-news-script`).
2. `banglaai_services.voice.prepare_text_for_tts()` normalizes output, chunks it, and attaches lexicon asset paths in `banglaai_metadata.voice_preparation`.
3. Mobile app (droid-news-server) runs full Dart pipeline → `flutter_tts`.
4. Web/API clients: call `POST /v1/voice/prepare` directly for TTS-ready text (no audio yet).

#### curl examples

Readiness check:

```bash
curl -s http://127.0.0.1:8080/v1/voice/readiness | jq .
```

Prepare text for TTS:

```bash
curl -s -X POST http://127.0.0.1:8080/v1/voice/prepare \
  -H 'Content-Type: application/json' \
  -d '{"text":"আজ ঢাকায় বৃষ্টি হচ্ছে। ট্রাফিক জ্যামে আটকে আছে যানবাহন।"}' | jq .
```

Chat with automatic voice prep on assistant output:

```bash
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "banglaai-news-script",
    "response_mode": "news_script",
    "messages": [{"role":"user","content":"আজকের আবহাওয়া সংক্ষেপে বলুন"}]
  }' | jq '.banglaai_metadata.voice_preparation'
```

Offline CLI (no server):

```bash
python3 scripts/voice_prepare.py --readiness
python3 scripts/voice_prepare.py "আজ ঢাকায় বৃষ্টি হচ্ছে।"
```

---

## Dual-development workflow

### BanglaAI developer (LLM)

1. Train/eval text models as today (`docs/TRAINING_PHASE.md`).
2. Use `banglaai-news-script` for concise, broadcast-style Bengali suited to reading aloud.
3. Run voice readiness check:

```python
from banglaai_services.voice import voice_readiness_report
print(voice_readiness_report())
```

4. Do **not** block CPT/SFT on voice assets.

### TTS developer (droid-news-server)

1. Clone/update: `external/droid-news-server` (or separate workspace + submodule).
2. Improve lexicon/prosody via `tools/tts_training/scripts/`.
3. Human-review `phonetic_review_candidates.csv` before promoting to runtime.
4. Export JSON; BanglaAI picks up paths from `configs/voice.yaml`.

### Shared contract (version together)

| Field | Owner | Notes |
|-------|-------|-------|
| Text style | BanglaAI SFT | `news_script` system prompt |
| Normalization rules | droid TTS | Dart today; Python port optional |
| Lexicon version | droid TTS | Bump path or version key in `voice.yaml` |
| Chunk boundaries | Shared spec | Sentence delimiters `.!?।` |

---

## Files added in BanglaAI (integration)

| File | Purpose |
|------|---------|
| `configs/voice.yaml` | External repo path, asset paths, pipeline flags, glossary |
| `src/banglaai_services/voice/` | Config, normalize, lexicon, pronunciation, fluency, chunking, prepare |
| `scripts/voice_prepare.py` | Offline E2E CLI (`--verbose`, `--readiness`) |
| `scripts/export_tts_knowledge_corpus.py` | JSONL export for future SFT/news-style training |
| `tests/test_voice.py`, `tests/test_api_voice.py` | Unit + rich API tests |
| `docs/VOICE_INTEGRATION.md` | This document |

### Knowledge absorbed from droid-news-server

| Asset | Role in BanglaAI |
|-------|------------------|
| `bangla_phoneme_guide.json` | Metadata / coverage attached to prepare output |
| `improved_bangla_phonetic_lexicon.json` (+ runtime fallback) | Speech-form lexicon lookup |
| `bangla_phonetic_lexicon.reviewed.v2.json` | Approved overlay entries |
| `bangla_pronunciation_rules.v2.json` | Code-mixed Latin → Bangla replacements |
| `bangla_fluency_rules.v2.json` | Connector + punctuation pause hints, LLM constraints |
| `bangla_pause_profile.v2.json` | Baseline pause timings |
| `bangla_chunking_policy.v2.json` | Char limits, split priority, merge threshold |
| `lib/core/tts/shared/bangla_acronyms.json` | Bengali acronym expansions in normalizer |
| `tools/tts_training/assets/tts/pronunciation/*.json` | Names, places, numbers, dates, currency glossaries |

### Example

```python
from banglaai_services.voice import prepare_text_for_tts, voice_readiness_report

print(voice_readiness_report())

prep = prepare_text_for_tts("আজ ঢাকায় বৃষ্টি হচ্ছে। ট্রাফিক জ্যামে আটকে আছে যানবাহন।")
print(prep.chunks)
print(prep.asset_paths)
```

---

## Next steps (ordered)

1. **Legal** — Confirm AppCraftr license for JSON asset reuse in BanglaAI products.
2. **Submodule** — Pin `external/droid-news-server` commits when co-developing.
3. **Lexicon promotion** — Human-review `phonetic_review_candidates.csv`; bump reviewed v2 entries.
4. **Neural TTS** — Phase C GPU job (VITS/coqui) per droid roadmap; separate from LLM training.
5. **Eval** — MOS/WER harness for spoken output; optional `tts_readiness` scorer in `banglaai_eval`.

---

## References

- BanglaAI data phases: [`DATA_STRATEGY.md`](DATA_STRATEGY.md)
- BanglaAI serving: [`serving.md`](serving.md) (`banglaai-news-script` alias)
- droid TTS docs: `external/droid-news-server/docs/tts.md`
- droid training: `external/droid-news-server/tools/tts_training/README.md`
