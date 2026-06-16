# Legal intake: c4_bn

| Field | Value |
|-------|-------|
| Source name | AllenAI C4 Bengali |
| Source URL | https://huggingface.co/datasets/allenai/c4 |
| Owner / contact | Allen Institute for AI |
| License class | ODC-By / Common Crawl Terms of Use |
| License status | **conditional** |
| Permission proof | This file (`docs/legal/sources/c4_bn.md`) |
| Expected size (MB) | ~4000 (Bengali config) |
| Language | bn |
| Domain | web crawl |
| Risk rating | medium |

## License

- **Name:** Open Data Commons Attribution License (ODC-By) + Common Crawl Terms of Use for underlying pages
- **URL:** https://huggingface.co/datasets/allenai/c4/blob/main/README.md · https://commoncrawl.org/terms-of-use/
- **Dataset card:** https://huggingface.co/datasets/allenai/c4

## Allowed training use

**Conditional** — C4 corpus is available for research/ML use, but individual web pages retain original licenses. Filter to permissively licensed documents before curated CPT.

## Attribution requirement

**Yes** — Attribute C4/AllenAI and Common Crawl; CC-BY pages require attribution.

## Conditions / notes

- **CONDITIONAL SOURCE** — Hold in `staging` until license-class tagging is applied.
- Use HF config `bn` for Bengali subset.
- Pilot `--max-docs` fetch only in build phase.

## Review

| Reviewed by | Data / Legal (automated intake) |
| Review date | 2026-06-16 |
