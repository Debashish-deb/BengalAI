"""Bangla data processing pipeline — master plan Pages 15–18."""

from banglaai_pipeline.dedup import DedupIndex, deduplicate_text
from banglaai_pipeline.ingest import ingest_raw_file, ingest_raw_directory
from banglaai_pipeline.langid import detect_language
from banglaai_pipeline.pipeline import PipelineResult, run_document_pipeline
from banglaai_pipeline.pii import detect_pii, redact_pii
from banglaai_pipeline.quality import quality_filter

__all__ = [
    "DedupIndex",
    "PipelineResult",
    "deduplicate_text",
    "detect_language",
    "detect_pii",
    "ingest_raw_directory",
    "ingest_raw_file",
    "quality_filter",
    "redact_pii",
    "run_document_pipeline",
]
