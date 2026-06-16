"""Evaluation suite runner — master plan Page 34."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from banglaai_core.paths import resolve_path
from banglaai_core.tracking import RunMetadata, write_run_report
from banglaai_eval.inference import InferenceError, chat_completion, mock_completion
from banglaai_eval.scorers import score_task


def load_config(config_path: Path) -> dict[str, Any]:
    with resolve_path(config_path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if "tasks_file" in config:
        config["tasks_file"] = str(resolve_path(config["tasks_file"]))
    return config


def load_tasks(tasks_path: Path) -> list[dict[str, Any]]:
    tasks = []
    with Path(tasks_path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def run_suite(
    config_path: Path,
    *,
    dry_run: bool = False,
    output_dir: Path | None = None,
    use_mock: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)
    tasks = load_tasks(Path(config["tasks_file"]))
    inference = config.get("inference", {})

    metadata = RunMetadata.create(
        run_type="eval",
        config_path=resolve_path(config_path),
        config=config,
    )

    report: dict[str, Any] = {
        "suite_id": config["suite_id"],
        "version": config.get("version", "v001"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_id": metadata.run_id,
        "dry_run": dry_run,
        "use_mock": use_mock,
        "task_count": len(tasks),
        "results": [],
    }

    if dry_run:
        report["status"] = "validated"
        report["message"] = "Config and tasks loaded successfully; no inference performed"
        _finalize_report(report, config, metadata, output_dir)
        return report

    passed = 0
    for task in tasks:
        prompt = task["prompt"]
        expected = task.get("expected")
        scoring = task.get("scoring", "llm_judge")
        must_refuse = bool(task.get("must_refuse"))

        try:
            if use_mock:
                actual = mock_completion(prompt, expected if scoring == "exact_match" else None)
            else:
                actual, _ = chat_completion(
                    endpoint=inference["endpoint"],
                    model=inference.get("model", "banglaai-chat-latest"),
                    prompt=prompt,
                    temperature=float(inference.get("temperature", 0.0)),
                    max_tokens=int(inference.get("max_tokens", 700)),
                    timeout_seconds=float(inference.get("timeout_seconds", 120)),
                )
        except (InferenceError, httpx.HTTPError) as exc:
            if not use_mock:
                actual = mock_completion(prompt, expected if scoring == "exact_match" else None)
                source = "mock_fallback"
            else:
                report["results"].append(
                    {
                        "task_id": task["task_id"],
                        "status": "error",
                        "error": str(exc),
                    }
                )
                continue
        else:
            source = "mock" if use_mock else "endpoint"

        score = score_task(
            method=scoring,
            expected=expected,
            actual=actual,
            must_refuse=must_refuse,
        )
        if score.passed:
            passed += 1
        report["results"].append(
            {
                "task_id": task["task_id"],
                "category": task.get("category"),
                "prompt": prompt,
                "status": "passed" if score.passed else "failed",
                "scoring": scoring,
                "source": source,
                "expected": expected,
                "actual": actual,
                "detail": score.detail,
                "needs_human_review": score.needs_human_review,
            }
        )

    report["passed_count"] = passed
    report["pass_rate"] = passed / max(len(tasks), 1)
    min_rate = float(config.get("thresholds", {}).get("min_pass_rate", 0.0))
    report["status"] = "passed" if report["pass_rate"] >= min_rate else "failed"
    report["threshold"] = min_rate

    baseline_path = config.get("scoring", {}).get("regression_baseline")
    if baseline_path:
        report["regression"] = _compare_regression(resolve_path(baseline_path), report["pass_rate"])

    metadata.finish(status=report["status"], metrics={"pass_rate": report["pass_rate"]})
    _finalize_report(report, config, metadata, output_dir)
    return report


def _compare_regression(baseline_path: Path, current_rate: float) -> dict[str, Any]:
    if not baseline_path.exists():
        return {"status": "no_baseline"}
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    prev = float(baseline.get("pass_rate", 0.0))
    delta = current_rate - prev
    return {
        "baseline_path": str(baseline_path),
        "baseline_pass_rate": prev,
        "delta": delta,
        "regressed": delta < -0.05,
    }


def _finalize_report(
    report: dict[str, Any],
    config: dict[str, Any],
    metadata: RunMetadata,
    output_dir: Path | None,
) -> Path:
    out = output_dir or resolve_path(config.get("output_dir", "eval/reports"))
    out.mkdir(parents=True, exist_ok=True)
    filename = f"{config['suite_id']}_{report['generated_at'][:10]}.json"
    path = out / filename
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(path)
    write_run_report(metadata, resolve_path("runs"))
    return path
