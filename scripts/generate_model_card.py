#!/usr/bin/env python3
"""Fill model_card_template.md from eval reports and manifest metadata."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from banglaai_core.paths import get_repo_root, resolve_path


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _latest_reports(reports_dir: Path) -> dict[str, dict]:
    by_suite: dict[str, tuple[str, dict]] = {}
    for report_path in sorted(reports_dir.glob("*.json")):
        payload = _load_json(report_path)
        suite_id = str(payload.get("suite_id", report_path.stem))
        generated_at = str(payload.get("generated_at", ""))
        current = by_suite.get(suite_id)
        if current is None or generated_at >= current[0]:
            by_suite[suite_id] = (generated_at, payload)
    return {suite_id: payload for suite_id, (_, payload) in by_suite.items()}


def _find_manifest_meta(manifests_dir: Path) -> dict | None:
    candidates = sorted(manifests_dir.glob("*.meta.json"))
    if not candidates:
        return None
    return _load_json(candidates[-1])


def _format_eval_section(reports: dict[str, dict]) -> str:
    if not reports:
        return "- (no eval reports found in eval/reports/)"
    lines: list[str] = []
    for suite_id in sorted(reports):
        report = reports[suite_id]
        pass_rate = report.get("pass_rate")
        status = report.get("status", "unknown")
        task_count = report.get("task_count", "?")
        rate_text = f"{pass_rate:.0%}" if isinstance(pass_rate, (int, float)) else "n/a"
        lines.append(
            f"- **{suite_id}**: {status} — pass rate {rate_text} ({task_count} tasks)"
        )
    return "\n".join(lines)


def _safety_pass_rate(reports: dict[str, dict]) -> str:
    for suite_id, report in reports.items():
        if "safety" in suite_id:
            pass_rate = report.get("pass_rate")
            if isinstance(pass_rate, (int, float)):
                return f"{pass_rate:.0%}"
    return "n/a"


def generate_model_card(
    *,
    template_path: Path,
    output_path: Path,
    manifest_meta: dict | None,
    reports: dict[str, dict],
    model_name: str,
    model_version: str,
    base_model: str,
) -> Path:
    template = template_path.read_text(encoding="utf-8")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    manifest_version = manifest_meta.get("manifest_version", "n/a") if manifest_meta else "n/a"
    approved_count = (
        manifest_meta.get("approved_document_count", "n/a") if manifest_meta else "n/a"
    )
    manifest_sha = manifest_meta.get("manifest_sha256", "n/a") if manifest_meta else "n/a"

    replacements = {
        "**Name:**": f"**Name:** {model_name}",
        "**Version / checkpoint SHA-256:**": f"**Version / checkpoint SHA-256:** {model_version}",
        "**Base model:**": f"**Base model:** {base_model}",
        "**Training dates:**": f"**Training dates:** {now} (generated card — update after real training)",
        "- Manifest version:": f"- Manifest version: {manifest_version}",
        "- Approved document count:": f"- Approved document count: {approved_count}",
        "- Domain mix (see corpus map Page 11):": (
            "- Domain mix (see corpus map Page 11): see manifest meta sources"
            if manifest_meta
            else "- Domain mix (see corpus map Page 11): n/a"
        ),
        "- Suite reports in `eval/reports/`:": f"- Suite reports in `eval/reports/`:\n{_format_eval_section(reports)}",
        "- Human eval summary:": "- Human eval summary: pending — run human evaluation workflow (Page 36)",
        "- Safety eval pass rate:": f"- Safety eval pass rate: {_safety_pass_rate(reports)}",
        "- Model weights license:": "- Model weights license: FILL_ME — verify base model license before release",
        "- Training data licenses: see `data/audits/`": (
            f"- Training data licenses: see `data/audits/` (manifest SHA-256: {manifest_sha})"
        ),
    }

    filled = template
    for marker, value in replacements.items():
        filled = filled.replace(marker, value, 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(filled, encoding="utf-8")
    return output_path


def main() -> None:
    root = get_repo_root()
    parser = argparse.ArgumentParser(description="Generate BanglaAI model card from eval + manifest data")
    parser.add_argument(
        "--template",
        type=Path,
        default=root / "docs" / "model_card_template.md",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "docs" / "model_card.md",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=root / "eval" / "reports",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=root / "data" / "manifests",
    )
    parser.add_argument("--model-name", default="BanglaAI-Chat-14B")
    parser.add_argument("--model-version", default="PLACEHOLDER — set checkpoint SHA-256")
    parser.add_argument("--base-model", default="Qwen/Qwen3-14B-Base")
    args = parser.parse_args()

    reports = _latest_reports(resolve_path(args.reports_dir))
    manifest_meta = _find_manifest_meta(resolve_path(args.manifests_dir))
    output = generate_model_card(
        template_path=resolve_path(args.template),
        output_path=resolve_path(args.output),
        manifest_meta=manifest_meta,
        reports=reports,
        model_name=args.model_name,
        model_version=args.model_version,
        base_model=args.base_model,
    )
    print(f"Model card written → {output}")


if __name__ == "__main__":
    main()
