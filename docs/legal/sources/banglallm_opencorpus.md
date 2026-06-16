# Legal intake: banglallm_opencorpus

| Field | Value |
|-------|-------|
| Source name | BanglaLLM cited open Bengali resources |
| Source URL | https://github.com/banglallm/banglallm |
| Owner / contact | BanglaLLM Project |
| License class | Apache-2.0 (code) + upstream CC licenses |
| License status | **conditional** |
| Permission proof | This file (`docs/legal/sources/banglallm_opencorpus.md`) |
| Expected size (MB) | ~500 (referenced corpora combined) |
| Language | bn |
| Domain | mixed |
| Risk rating | medium |

## License

- **Name:** Apache License 2.0 (repository code); training data inherits upstream licenses (Wikipedia CC BY-SA, OSCAR/Common Crawl, etc.)
- **URL:** https://github.com/banglallm/banglallm/blob/main/LICENSE
- **Paper / docs:** https://arxiv.org/abs/2407.03775

## Allowed training use

**Conditional** — BanglaLLM code is Apache-2.0; **text corpora must be licensed separately** via their upstream sources (registered individually in `sources.csv`). Do not treat this entry as blanket approval.

## Attribution requirement

**Yes** — Cite BanglaLLM paper and each upstream corpus per its license.

## Conditions / notes

- **CONDITIONAL SOURCE** — Use as bibliographic reference only; actual downloads go through `wikipedia_bn_202311`, `oscar_bn_2023`, etc.
- Pilot fetch may include BanglaLLM-published sample shards if explicitly CC-licensed on HuggingFace.

## Review

| Reviewed by | Data / Legal (automated intake) |
| Review date | 2026-06-16 |
