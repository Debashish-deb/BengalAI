# Evaluation guide

## Run a suite

```bash
python eval/run_all.py --suite bangla_core_v001 --dry-run
python eval/run_all.py --model checkpoints/banglaai-chat-14b-v001 --suite bangla_core_v001
```

## Suite files

Add JSONL task files under `eval_suites/` and matching YAML under `configs/eval/`.

Planned suites (Page 35):

- `bangla_core_v001` — general ability (included)
- `bangla_math_v001` — mathematical reasoning
- `bangla_translation_v001` — bilingual quality
- `bangla_news_style_v001` — anchor register
- `bangla_tutor_v001` — step-by-step explanations
- `bangla_safety_v001` — safety and refusal
- `bangla_hallucination_v001` — fabrication detection

## Scoring methods

- `exact_match` — deterministic string match
- `llm_judge` — requires judge model endpoint
- `human_review_flag` — queues for native speaker review

Evaluation reports must include example outputs, aggregated scores, failure modes, and regression comparison.
