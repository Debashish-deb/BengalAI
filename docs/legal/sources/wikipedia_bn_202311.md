# Legal intake: wikipedia_bn_202311

| Field | Value |
|-------|-------|
| Source name | Wikimedia Wikipedia Bengali (20231101.bn) |
| Source URL | https://huggingface.co/datasets/wikimedia/wikipedia |
| Owner / contact | Wikimedia Foundation |
| License class | CC BY-SA 3.0 |
| License status | **approved** |
| Permission proof | This file (`docs/legal/sources/wikipedia_bn_202311.md`) |
| Expected size (MB) | ~500 (full dump); pilot subset only in build phase |
| Language | bn |
| Domain | encyclopedia |
| Risk rating | low |

## License

- **Name:** Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)
- **URL:** https://creativecommons.org/licenses/by-sa/3.0/
- **Dataset card:** https://huggingface.co/datasets/wikimedia/wikipedia/blob/main/README.md

## Allowed training use

**Yes** — Wikipedia text is explicitly licensed for reuse including ML training, subject to ShareAlike and attribution terms.

## Attribution requirement

**Yes** — Must credit Wikimedia contributors and link to the license. ShareAlike applies to derivative works distributed under the same license terms.

## Conditions / notes

- Strip Wikipedia markup and navigation boilerplate during curation.
- Do not treat infobox/metadata as standalone training rows without context.
- Pilot subset downloaded via HuggingFace `datasets` API for build-phase manifest validation only.

## Review

| Reviewed by | Data / Legal (automated intake) |
| Review date | 2026-06-16 |
