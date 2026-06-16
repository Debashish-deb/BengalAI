# Legal intake: oscar_bn_2023

| Field | Value |
|-------|-------|
| Source name | OSCAR-2301 Bengali (unshuffled deduplicated) |
| Source URL | https://huggingface.co/datasets/oscar-corpus/OSCAR-2301 |
| Owner / contact | OSCAR / Inria |
| License class | OSCAR License + Common Crawl Terms of Use |
| License status | **conditional** |
| Permission proof | This file (`docs/legal/sources/oscar_bn_2023.md`) |
| Expected size (MB) | ~8000 (Bengali subset) |
| Language | bn |
| Domain | web crawl |
| Risk rating | high |

## License

- **Name:** OSCAR Corpus License (derived from Common Crawl)
- **URL:** https://oscar-project.org/documentation/oscar/ · https://commoncrawl.org/terms-of-use/
- **Dataset card:** https://huggingface.co/datasets/oscar-corpus/OSCAR-2301

## Allowed training use

**Conditional** — OSCAR permits research and ML use of the corpus as a whole, but **individual documents retain their original licenses**. Training on the full dump without per-page license filtering is **not approved for curated tier**.

## Attribution requirement

**Review required** — Attribute OSCAR/Common Crawl; per-page attribution may be required for CC-BY documents.

## Conditions / notes

- **CONDITIONAL SOURCE** — Must filter to CC-BY, CC0, or public-domain pages before curated CPT.
- Exclude documents with unknown or restrictive upstream licenses.
- Production scale requires automated license-class tagging (see master plan Pages 9–12).
- Pilot subset OK for pipeline validation only (`staging` tier).

## Review

| Reviewed by | Data / Legal (automated intake) |
| Review date | 2026-06-16 |
