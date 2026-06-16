#!/usr/bin/env python3
"""Offline voice text-prep CLI — exercises banglaai_services.voice end-to-end."""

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

from banglaai_services.voice import (  # noqa: E402
    load_voice_config,
    prepare_text_for_tts,
    prepared_speech_to_dict,
    voice_readiness_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Bengali text for TTS playback")
    parser.add_argument("text", nargs="?", help="Text to prepare (or use --file)")
    parser.add_argument("--file", type=Path, help="Read text from a UTF-8 file")
    parser.add_argument(
        "--config",
        type=Path,
        help="Voice config YAML (default: configs/voice.yaml or BANGLAAI_VOICE_CONFIG)",
    )
    parser.add_argument("--readiness", action="store_true", help="Print readiness report only")
    parser.add_argument("--language", default=None, help="BCP-47 language tag, e.g. bn-BD")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print pronunciation/fluency overrides per chunk",
    )
    args = parser.parse_args()

    config = load_voice_config(args.config)

    if args.readiness:
        report = voice_readiness_report(config)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("ready_for_prepare") else 1

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        parser.error("provide text argument, --file, or --readiness")

    prepared = prepare_text_for_tts(text, config=config, language=args.language)
    payload = prepared_speech_to_dict(prepared)

    if args.verbose:
        print("=== pipeline stages ===", file=sys.stderr)
        print(json.dumps(prepared.pipeline_stages, ensure_ascii=False, indent=2), file=sys.stderr)
        for chunk in prepared.chunk_details:
            print(f"\n--- chunk {chunk.index} ---", file=sys.stderr)
            print(f"display: {chunk.text}", file=sys.stderr)
            print(f"speech:  {chunk.speech_text}", file=sys.stderr)
            if chunk.pronunciation_overrides:
                print("overrides:", file=sys.stderr)
                for item in chunk.pronunciation_overrides:
                    print(
                        f"  [{item.source}] {item.surface} -> {item.pronunciation}",
                        file=sys.stderr,
                    )
            print(f"pause_ms_after: {chunk.pause_ms_after}", file=sys.stderr)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if prepared.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
