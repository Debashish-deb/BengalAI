#!/usr/bin/env python3
"""Export TTS-normalized corpus samples for future BanglaAI SFT / news-style training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from banglaai_services.voice import load_voice_config, prepare_text_for_tts, prepared_speech_to_dict  # noqa: E402


def _iter_samples(manifest: Path) -> list[str]:
    if manifest.suffix == ".jsonl":
        texts: list[str] = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("text", "content", "body", "prompt"):
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    texts.append(value.strip())
                    break
        return texts

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        out: list[str] = []
        for item in payload:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                for key in ("text", "content", "body", "title"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        out.append(value.strip())
                        break
        return out
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Export TTS knowledge corpus as JSONL")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "external/droid-news-server/tools/tts_training/scripts/sample_articles.json",
        help="JSON/JSONL source texts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/staging/tts_knowledge_corpus.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max samples (0 = all)")
    args = parser.parse_args()

    config = load_voice_config()
    samples = _iter_samples(args.manifest)
    if args.limit:
        samples = samples[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for text in samples:
            prepared = prepare_text_for_tts(text, config=config)
            record = {
                "raw": prepared.raw,
                "normalized": prepared.normalized,
                "speech_text": prepared.speech_text,
                "chunks": prepared.chunks,
                "chunk_details": prepared_speech_to_dict(prepared)["chunk_details"],
                "pipeline_stages": prepared.pipeline_stages,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
