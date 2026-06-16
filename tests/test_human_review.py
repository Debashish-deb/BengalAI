"""Human review export tests."""

import json

import pytest

from banglaai_eval.human_review import (
    RUBRIC_DIMENSIONS,
    build_review_record,
    export_reviews_jsonl,
    filter_review_tasks,
    serialize_reviews_jsonl,
    validate_rubric_scores,
)
from banglaai_eval.reports import list_eval_reports


SAMPLE_REPORT = {
    "suite_id": "bangla_core_v001",
    "run_id": "abc-123",
    "pass_rate": 1.0,
    "results": [
        {
            "task_id": "core_qa_001",
            "needs_human_review": False,
            "status": "passed",
            "prompt": "test",
            "actual": "answer",
        },
        {
            "task_id": "core_writing_001",
            "needs_human_review": True,
            "status": "passed",
            "prompt": "এই বাক্যটি ঠিক করো",
            "actual": "mock output",
            "scoring": "human_review_flag",
        },
    ],
}


def test_filter_review_tasks():
    tasks = filter_review_tasks(SAMPLE_REPORT)
    assert len(tasks) == 1
    assert tasks[0]["task_id"] == "core_writing_001"


def test_validate_rubric_scores():
    scores = {dim: 4 for dim in RUBRIC_DIMENSIONS}
    assert validate_rubric_scores(scores) == scores


def test_validate_rubric_scores_rejects_out_of_range():
    scores = {dim: 4 for dim in RUBRIC_DIMENSIONS}
    scores["overall"] = 6
    with pytest.raises(ValueError, match="overall"):
        validate_rubric_scores(scores)


def test_build_review_record():
    task = filter_review_tasks(SAMPLE_REPORT)[0]
    scores = {dim: 3 for dim in RUBRIC_DIMENSIONS}
    record = build_review_record(
        SAMPLE_REPORT,
        task,
        rubric_scores=scores,
        reviewer="tester",
        notes="looks ok",
        reviewed_at="2026-06-16T12:00:00+00:00",
    )
    assert record["review_id"] == "abc-123:core_writing_001"
    assert record["rubric_scores"]["overall"] == 3
    assert record["reviewer"] == "tester"


def test_serialize_reviews_jsonl():
    task = filter_review_tasks(SAMPLE_REPORT)[0]
    scores = {dim: 5 for dim in RUBRIC_DIMENSIONS}
    record = build_review_record(SAMPLE_REPORT, task, rubric_scores=scores)
    text = serialize_reviews_jsonl([record])
    lines = text.strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["task_id"] == "core_writing_001"


def test_export_reviews_jsonl(tmp_path):
    task = filter_review_tasks(SAMPLE_REPORT)[0]
    scores = {dim: 4 for dim in RUBRIC_DIMENSIONS}
    record = build_review_record(SAMPLE_REPORT, task, rubric_scores=scores)
    path = export_reviews_jsonl([record], output_dir=tmp_path, filename="reviews.jsonl")
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["suite_id"] == "bangla_core_v001"


def test_list_eval_reports(tmp_path):
    reports_dir = tmp_path / "reports"
    runs_dir = tmp_path / "runs"
    reports_dir.mkdir()
    runs_dir.mkdir()

    report = {
        "suite_id": "bangla_math_v001",
        "run_id": "run-1",
        "pass_rate": 0.5,
        "task_count": 2,
        "passed_count": 1,
        "status": "failed",
        "generated_at": "2026-06-16T10:00:00+00:00",
        "results": [{"needs_human_review": True}, {"needs_human_review": False}],
    }
    (reports_dir / "bangla_math_v001_2026-06-16.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    (runs_dir / "eval_run-1.json").write_text(
        json.dumps({"run_id": "run-1", "git_commit": "abc"}),
        encoding="utf-8",
    )

    items = list_eval_reports(reports_dir=reports_dir, runs_dir=runs_dir)
    assert len(items) == 1
    assert items[0]["suite_id"] == "bangla_math_v001"
    assert items[0]["needs_human_review_count"] == 1
    assert items[0]["run"]["git_commit"] == "abc"
