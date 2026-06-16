#!/usr/bin/env python3
"""Download pilot subsets of open-source Bengali corpora into data/raw/<source_id>/.

Only fetches sources marked approved or conditional in data/manifests/sources.csv
with documented licenses. Skips paywalled, gated (without HF_TOKEN), or
unclear-license datasets.

Optional dependency: ``datasets`` (install via ``pip install -e \".[train]\"``).
Without it, approved sources fall back to urllib-based Wikipedia fetch where possible.

Usage:
    python scripts/fetch_opensource_corpus.py --dry-run
    python scripts/fetch_opensource_corpus.py --max-docs 5 --ingest
    python scripts/fetch_opensource_corpus.py --source wikipedia_bn_202311 --max-docs 10
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from banglaai_core.paths import get_repo_root, resolve_path  # noqa: E402
from banglaai_core.config import storage_path  # noqa: E402

SOURCES_CSV = "data/manifests/sources.csv"
RAW_ROOT = "data/raw"
RATE_LIMIT_SEC = 0.5
MIN_TEXT_CHARS = 120

# HuggingFace dataset specs: (repo_id, config, text_field, split, row_filter)
HF_SPECS: dict[str, tuple[str, str | None, str, str, Callable[[dict], bool] | None]] = {
    "wikipedia_bn_202311": ("wikimedia/wikipedia", "20231101.bn", "text", "train", None),
    "bengali_ai_sentiment": ("khondoker/SentNoB", None, "Data", "train", None),
    "bengali_ai_bn_books": ("mHossain/BanglaBook", None, "text", "train", None),
    "sangraha_bn": ("ai4bharat/sangraha", "verified", "text", "ben", None),
    "indiccorp_bn": ("ai4bharat/IndicCorpV2", None, "text", "ben_Beng", None),
    "c4_bn": ("allenai/c4", "bn", "text", "train", None),
    "fineweb_edu_bn": (
        "HuggingFaceFW/fineweb-edu",
        None,
        "text",
        "train",
        lambda row: str(row.get("language", "")).lower() == "bn",
    ),
}

SKIP_SOURCES = frozenset({"banglallm_opencorpus"})
MANUAL_SKIP = frozenset(
    {
        "oscar_bn_2023",  # gated on HF without token
        "fineweb_ccby_bn",  # requires CC-BY metadata filter job at scale
        "mc4_bn",  # legacy script-based HF entry deprecated
        "cc100_bn",  # facebook/cc100 unavailable on HF
    }
)
LOCAL_SOURCE_PREFIX = "source_selfauth_"


@dataclass
class SourceRow:
    source_id: str
    source_name: str
    license_class: str
    license_status: str
    permission_evidence: str
    risk_rating: str


@dataclass
class FetchResult:
    source_id: str
    docs_written: int
    skipped: bool
    reason: str = ""


def _text_looks_bengali(text: str) -> bool:
    if len(text) < MIN_TEXT_CHARS:
        return False
    bengali = sum(1 for ch in text if "\u0980" <= ch <= "\u09FF")
    return bengali / max(len(text), 1) >= 0.15


def load_allowed_sources(sources_path: Path) -> list[SourceRow]:
    rows: list[SourceRow] = []
    with sources_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            status = row["license_status"].strip()
            if status not in {"approved", "conditional"}:
                continue
            rows.append(
                SourceRow(
                    source_id=row["source_id"].strip(),
                    source_name=row["source_name"].strip(),
                    license_class=row["license_class"].strip(),
                    license_status=status,
                    permission_evidence=row["permission_evidence"].strip(),
                    risk_rating=row["risk_rating"].strip(),
                )
            )
    return rows


def _extract_text(row: dict[str, Any], field: str) -> str:
    value = row.get(field, "")
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value if v)
    return str(value).strip()


def _write_doc(out_dir: Path, index: int, text: str, meta: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_path = out_dir / f"doc_{index:05d}.txt"
    doc_path.write_text(text.strip() + "\n", encoding="utf-8")
    meta_path = out_dir / f"doc_{index:05d}.meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc_path


def _iter_hf_rows(repo_id: str, config: str | None, split: str) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore[import-untyped]

    kwargs: dict[str, Any] = {"split": split, "streaming": True, "trust_remote_code": False}
    if config:
        ds = load_dataset(repo_id, config, **kwargs)
    else:
        ds = load_dataset(repo_id, **kwargs)
    yield from ds


def _count_local_docs(source_id: str, raw_root: Path) -> int:
    subdir = raw_root / source_id
    if subdir.is_dir():
        return len(list(subdir.glob("*.txt")))
    return len(list(raw_root.glob(f"{source_id}*.txt")))


def fetch_hf_source(
    source_id: str,
    *,
    max_docs: int,
    dry_run: bool,
    raw_root: Path,
) -> FetchResult:
    if source_id in SKIP_SOURCES:
        return FetchResult(source_id, 0, True, "bibliographic reference only")
    if source_id in MANUAL_SKIP:
        return FetchResult(source_id, 0, True, f"manual skip ({source_id}); see legal intake notes")

    spec = HF_SPECS.get(source_id)
    if spec is None:
        return FetchResult(source_id, 0, True, f"no HF spec for {source_id}")

    repo_id, config, text_field, split, row_filter = spec
    out_dir = raw_root / source_id

    if dry_run:
        return FetchResult(source_id, min(max_docs, 1), False, f"dry-run HF {repo_id}")

    try:
        rows = _iter_hf_rows(repo_id, config, split)
    except Exception as exc:  # noqa: BLE001
        return FetchResult(source_id, 0, True, f"HF load failed: {exc}")

    written = 0
    scanned = 0
    max_scan = max(max_docs * 50, 200)
    try:
        for row in rows:
            scanned += 1
            if row_filter and not row_filter(row):
                if scanned >= max_scan:
                    break
                continue
            text = _extract_text(row, text_field)
            if not _text_looks_bengali(text):
                if scanned >= max_scan:
                    break
                continue
            meta = {
                "source_id": source_id,
                "hf_repo": repo_id,
                "hf_config": config,
                "hf_split": split,
                "license_note": "pilot subset — verify dataset card before production",
            }
            _write_doc(out_dir, written, text, meta)
            written += 1
            time.sleep(RATE_LIMIT_SEC)
            if written >= max_docs:
                break
    except Exception as exc:  # noqa: BLE001
        if written:
            return FetchResult(source_id, written, False, f"partial fetch stopped: {exc}")
        return FetchResult(source_id, 0, True, f"HF stream failed: {exc}")

    if written == 0:
        return FetchResult(source_id, 0, True, "no qualifying Bengali documents found")
    return FetchResult(source_id, written, False)


def fetch_wikipedia_fallback(*, max_docs: int, dry_run: bool, raw_root: Path) -> FetchResult:
    """Minimal urllib fallback when ``datasets`` is unavailable."""
    source_id = "wikipedia_bn_202311"
    out_dir = raw_root / source_id
    if dry_run:
        return FetchResult(source_id, 1, False, "dry-run urllib Wikipedia API")

    api = (
        "https://bn.wikipedia.org/w/api.php?"
        "action=query&format=json&prop=extracts&explaintext=1&"
        f"generator=random&grnnamespace=0&grnlimit={max_docs}"
    )
    request = urllib.request.Request(
        api,
        headers={
            "User-Agent": "BanglaAI/0.2 (pilot corpus fetch; +https://github.com/banglaai)",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as exc:
        return FetchResult(source_id, 0, True, f"Wikipedia API failed: {exc}")

    pages = payload.get("query", {}).get("pages", {})
    written = 0
    for page_id, page in pages.items():
        if page_id == "-1":
            continue
        text = page.get("extract", "")
        if not _text_looks_bengali(text):
            continue
        meta = {
            "source_id": source_id,
            "pageid": page_id,
            "title": page.get("title", ""),
            "license": "CC BY-SA 3.0",
        }
        _write_doc(out_dir, written, text, meta)
        written += 1
        time.sleep(RATE_LIMIT_SEC)

    return FetchResult(
        source_id,
        written,
        written == 0,
        "" if written else "Wikipedia fallback returned no Bengali text",
    )


def run_fetch(
    *,
    sources: list[SourceRow],
    max_docs: int,
    dry_run: bool,
    raw_root: Path,
    use_hf: bool,
) -> list[FetchResult]:
    results: list[FetchResult] = []
    hf_available = False
    if use_hf:
        try:
            import datasets  # noqa: F401

            hf_available = True
        except ImportError:
            hf_available = False

    for source in sources:
        if source.source_id in SKIP_SOURCES:
            results.append(
                FetchResult(source.source_id, 0, True, "bibliographic reference only")
            )
            continue

        if source.source_id.startswith(LOCAL_SOURCE_PREFIX):
            existing = _count_local_docs(source.source_id, raw_root)
            results.append(
                FetchResult(
                    source.source_id,
                    existing,
                    False,
                    "local self-authored corpus present" if existing else "no local files",
                )
            )
            continue

        evidence = resolve_path(source.permission_evidence)
        if not evidence.is_file():
            results.append(
                FetchResult(
                    source.source_id,
                    0,
                    True,
                    f"missing permission evidence: {source.permission_evidence}",
                )
            )
            continue

        try:
            if hf_available and source.source_id in HF_SPECS:
                result = fetch_hf_source(
                    source.source_id, max_docs=max_docs, dry_run=dry_run, raw_root=raw_root
                )
            elif source.source_id == "wikipedia_bn_202311":
                result = fetch_wikipedia_fallback(
                    max_docs=max_docs, dry_run=dry_run, raw_root=raw_root
                )
            elif source.source_id in MANUAL_SKIP:
                result = FetchResult(
                    source.source_id,
                    0,
                    True,
                    f"manual skip ({source.source_id}); see legal intake notes",
                )
            else:
                result = FetchResult(
                    source.source_id,
                    0,
                    True,
                    "install datasets (`pip install -e \".[train]\"`) for HF fetch",
                )
        except Exception as exc:  # noqa: BLE001
            result = FetchResult(source.source_id, 0, True, f"unexpected error: {exc}")

        results.append(result)
        time.sleep(RATE_LIMIT_SEC)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch open-source Bengali pilot corpora")
    parser.add_argument("--sources", type=Path, default=resolve_path(SOURCES_CSV))
    parser.add_argument("--raw-root", type=Path, default=resolve_path(RAW_ROOT))
    parser.add_argument("--max-docs", type=int, default=3, help="Max documents per source")
    parser.add_argument("--source", action="append", dest="only_sources", help="Limit to source_id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-hf", action="store_true", help="Skip HuggingFace even if installed")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Run registry ingest after fetch into bangla_cpt_v001.jsonl",
    )
    parser.add_argument("--manifest-version", default="v001")
    args = parser.parse_args()

    repo_root = get_repo_root()
    sources_path = resolve_path(args.sources, base=repo_root)
    raw_root = resolve_path(args.raw_root, base=repo_root)

    allowed = load_allowed_sources(sources_path)
    if args.only_sources:
        only = set(args.only_sources)
        allowed = [s for s in allowed if s.source_id in only]

    if not allowed:
        print("No eligible sources to fetch.", file=sys.stderr)
        return 1

    print(f"Fetching pilot corpus: {len(allowed)} source(s), max_docs={args.max_docs}, dry_run={args.dry_run}")
    results = run_fetch(
        sources=allowed,
        max_docs=args.max_docs,
        dry_run=args.dry_run,
        raw_root=raw_root,
        use_hf=not args.no_hf,
    )

    total_new = 0
    skipped = 0
    for result in results:
        status = "SKIP" if result.skipped else "OK"
        detail = f" — {result.reason}" if result.reason else ""
        print(f"  [{status}] {result.source_id}: {result.docs_written} docs{detail}")
        if not result.skipped and result.source_id not in SKIP_SOURCES:
            if not result.source_id.startswith(LOCAL_SOURCE_PREFIX):
                total_new += result.docs_written
        if result.skipped:
            skipped += 1

    raw_total = len(list(raw_root.rglob("*.txt")))
    print(
        f"Fetch complete: {total_new} new HF/API docs this run; "
        f"{raw_total} total .txt under {raw_root} ({skipped} sources skipped)"
    )

    if args.ingest and not args.dry_run:
        from banglaai_pipeline.ingest import ingest_raw_directory

        output = storage_path("manifests_root") / f"bangla_cpt_{args.manifest_version}.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        manifest = ingest_raw_directory(
            raw_dir=raw_root,
            sources_csv=sources_path,
            manifest_version=args.manifest_version,
            output_manifest=output,
        )
        print(
            f"Ingested {manifest['approved_document_count']} approved documents "
            f"→ {output}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
