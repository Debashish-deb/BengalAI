"""Tests for model card generation script."""

from pathlib import Path

from banglaai_core.paths import get_repo_root

ROOT = get_repo_root()


def test_generate_model_card(tmp_path):
    import scripts.generate_model_card as gen

    template = ROOT / "docs" / "model_card_template.md"
    output = tmp_path / "model_card.md"
    reports = gen._latest_reports(ROOT / "eval" / "reports")
    meta = gen._find_manifest_meta(ROOT / "data" / "manifests")
    gen.generate_model_card(
        template_path=template,
        output_path=output,
        manifest_meta=meta,
        reports=reports,
        model_name="BanglaAI-Chat-14B",
        model_version="test-sha",
        base_model="Qwen/Qwen3-14B-Base",
    )
    text = output.read_text(encoding="utf-8")
    assert "BanglaAI-Chat-14B" in text
    assert "test-sha" in text
    assert "bangla_core_v001" in text or "Suite reports" in text
