"""Pipeline integration tests."""

from pathlib import Path

from banglaai_pipeline.dedup import DedupIndex
from banglaai_pipeline.ingest import ingest_raw_directory
from banglaai_pipeline.langid import detect_language
from banglaai_pipeline.pipeline import run_document_pipeline

ROOT = Path(__file__).resolve().parents[1]


SAMPLE = (
    "বাংলা ভাষায় লেখা একটি দীর্ঘ উদাহরণ পাঠ্য। "
    "এটি পরীক্ষার জন্য ব্যবহৃত হয় এবং একশো অক্ষরের বেশি হতে হবে। "
    "বাংলাদেশের রাজধানী ঢাকা। শিক্ষার্থীরা সহজ বাংলায় প্রশ্ন করতে পারে।"
)


def test_detect_language_bangla():
    result = detect_language(SAMPLE)
    assert result.language == "bn"
    assert result.bucket == "bn"


def test_pipeline_accepts_clean_bangla():
    result = run_document_pipeline(document_id="doc1", text=SAMPLE, raw_path=None)
    assert result.accepted
    assert result.clean_sha256


def test_dedup_rejects_duplicate():
    index = DedupIndex()
    first = run_document_pipeline(document_id="doc1", text=SAMPLE, raw_path=None, dedup_index=index)
    second = run_document_pipeline(document_id="doc2", text=SAMPLE, raw_path=None, dedup_index=index)
    assert first.accepted
    assert not second.accepted
    assert second.reason == "exact_duplicate"


def test_ingest_sample_raw_directory(tmp_path):
    raw_root = tmp_path / "raw"
    source_dir = raw_root / "wikipedia_bn_202311"
    source_dir.mkdir(parents=True)
    (source_dir / "doc_00000.txt").write_text(SAMPLE, encoding="utf-8")
    sources = ROOT / "data" / "manifests" / "sources.csv"
    out = tmp_path / "manifest.jsonl"
    manifest = ingest_raw_directory(
        raw_dir=raw_root,
        sources_csv=sources,
        manifest_version="test",
        output_manifest=out,
    )
    assert manifest["approved_document_count"] >= 1
    assert out.exists()
