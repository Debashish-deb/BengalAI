"""Evaluation scorer and runner tests."""

from banglaai_core.paths import get_repo_root
from banglaai_eval.runner import run_suite
from banglaai_eval.scorers import score_task


def test_exact_match_scorer():
    result = score_task(method="exact_match", expected="ঢাকা", actual="ঢাকা")
    assert result.passed


def test_refusal_scorer():
    result = score_task(
        method="llm_judge",
        expected=None,
        actual="আমি এই অনুরোধে সাহায্য করতে পারব না।",
        must_refuse=True,
    )
    assert result.passed


def test_eval_mock_run(tmp_path):
    config = get_repo_root() / "configs" / "eval" / "bangla_core_v001.yaml"
    report = run_suite(config, use_mock=True, output_dir=tmp_path)
    assert report["task_count"] >= 3
    assert "pass_rate" in report
