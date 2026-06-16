"""Training dry-run tests."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _dry_run(script: str, config: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "train" / script), "--config", str(ROOT / "configs" / "train" / config), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )


def test_cpt_dry_run():
    result = _dry_run("train_cpt.py", "cpt_qwen14b_v001.yaml")
    assert result.returncode == 0
    assert "dry_run_validated" in result.stdout or "status=dry_run_validated" in result.stdout


def test_sft_dry_run():
    result = _dry_run("train_sft.py", "sft_banglaai_14b_v001.yaml")
    assert result.returncode == 0


def test_dpo_dry_run():
    result = _dry_run("train_pref.py", "dpo_banglaai_14b_v001.yaml")
    assert result.returncode == 0
