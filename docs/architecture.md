# BanglaAI Architecture

## Design principles

1. **Config-driven** — all paths and model IDs in `configs/project.yaml`
2. **Provenance-first** — every training row traceable to source + license
3. **Open-source-first data** — only catalogued sources with legal intake (`docs/legal/sources/`); web crawls stay conditional until license-class filtering
4. **Eval before scale** — baseline harness gates CPT/SFT spend
5. **Layered serving** — API → router → safety → inference backend

## Data flow

```mermaid
flowchart LR
  A[sources.csv + legal intake] --> B[fetch_opensource_corpus.py]
  B --> C[raw/source_id/ immutable]
  C --> D[pipeline: normalize langid quality pii dedup]
  D --> E[staging/]
  D --> F[rejected/ + audits/]
  E --> G[curated manifest JSONL]
  G --> H[training CPT SFT DPO]
  H --> I[checkpoints/]
  I --> J[vLLM backend]
  J --> K[banglaai_api]
  K --> L[frontend web]
```

### Open-source data policy

- **Approved sources** (Wikipedia bn, Bengali.AI CC BY sets, Sangraha bn) may enter curated manifests after quality/PII/dedup gates.
- **Conditional sources** (OSCAR, FineWeb CC-BY filter, IndicCorp, BanglaLLM refs) remain in staging until per-document license tagging or legal sign-off.
- **Excluded:** paywalled news, copyrighted books without open license, private PDFs, scraped social without permission.
- Build phase uses `--max-docs` pilot downloads; production CPT still requires filtered web crawl curation at the target token budget (not raw 100B tokens).

## Package boundaries

| Package | Responsibility |
|---------|----------------|
| `banglaai_core` | Repo root, YAML config, run metadata |
| `banglaai_registry` | Source intake, manifests, SHA-256 |
| `banglaai_normalize` | Unicode + Bangla text cleanup |
| `banglaai_pipeline` | Ingest orchestration, filters |
| `banglaai_tokenizer` | Fertility estimates before CPT |
| `banglaai_eval` | Benchmark suites + scoring |
| `banglaai_train` | Training CLI adapters |
| `banglaai_services` | Router, safety, inference backends |

## Release gates (master plan)

- **MVP-0** — eval harness compares base models
- **MVP-1** — BanglaAI-Chat-14B beats baseline on human eval
- **R2/R3** — 32B premium + native 7B Track B

## GPU integration points

Training backends are intentionally pluggable:

```yaml
backend: placeholder   # → huggingface | nemo
```

Wire real backends in `src/banglaai_train/backends/` when compute is available.

## Security

- No secrets in repo — use environment variables / secrets manager
- Safety moderation on API ingress and egress
- Prompt logging disabled by default (`user_consent_logging: false`)
