# Model card template — fill before any public release

## Model details
- **Name:** BanglaAI-Chat-14B
- **Version / checkpoint SHA-256:** PLACEHOLDER — set checkpoint SHA-256
- **Base model:** Qwen/Qwen3-14B-Base
- **Training dates:** 2026-06-16 (generated card — update after real training)

## Intended use
- Bangla conversation, tutoring, writing, translation, summarization
- **Out of scope:** medical advice, legal advice, current news without RAG

## Training data summary
- Manifest version: v001
- Approved document count: 1
- Domain mix (see corpus map Page 11): see manifest meta sources

## Evaluation
- Suite reports in `eval/reports/`:
- **bangla_core_v001**: passed — pass rate 100% (4 tasks)
- **bangla_math_v001**: passed — pass rate 100% (2 tasks)
- **bangla_safety_v001**: passed — pass rate 100% (2 tasks)
- Human eval summary: pending — run human evaluation workflow (Page 36)
- Safety eval pass rate: 100%

## Limitations
- May hallucinate on unverifiable prompts
- Register control depends on SFT data coverage

## License
- Model weights license: FILL_ME — verify base model license before release
- Training data licenses: see `data/audits/` (manifest SHA-256: ca88df3f4813b6598f7349cad3705451ad72861e2abc411f63f8153e383786b9)
