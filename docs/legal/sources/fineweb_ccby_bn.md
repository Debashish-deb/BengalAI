# Legal intake: fineweb_ccby_bn

| Field | Value |
|-------|-------|
| Source name | FineWeb-2 CC-BY Bengali filter |
| Source URL | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| Owner / contact | Hugging Face (FineWeb project) |
| License class | CC BY (subset filter) |
| License status | **conditional** |
| Permission proof | This file (`docs/legal/sources/fineweb_ccby_bn.md`) |
| Expected size (MB) | ~3000 (Bengali CC-BY portion) |
| Language | bn |
| Domain | web |
| Risk rating | high |

## License

- **Name:** Creative Commons Attribution (CC-BY subset only)
- **URL:** https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/main/README.md
- **FineWeb license docs:** https://github.com/huggingface/fineweb

## Allowed training use

**Conditional** — Only rows explicitly tagged as CC-BY in FineWeb metadata may enter curated training. Other rows must be excluded.

## Attribution requirement

**Yes** — CC-BY requires attribution to original authors where applicable.

## Conditions / notes

- **CONDITIONAL SOURCE** — Do not ingest non-CC-BY rows.
- Language filter to Bengali (`bn`) required.
- Full production download is multi-TB; build phase uses `--max-docs` pilot only.

## Review

| Reviewed by | Data / Legal (automated intake) |
| Review date | 2026-06-16 |
