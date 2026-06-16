"""CLI for dataset registry operations."""

from __future__ import annotations

import argparse
from pathlib import Path

from banglaai_core.paths import resolve_path
from banglaai_pipeline.ingest import ingest_raw_directory
from banglaai_registry.audit import run_license_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="BanglaAI dataset registry")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest raw text files into a versioned manifest")
    ingest.add_argument("--sources", type=Path, required=True)
    ingest.add_argument("--raw-dir", type=Path, required=True)
    ingest.add_argument("--output", type=Path, required=True)
    ingest.add_argument("--manifest-version", default="v001")
    ingest.add_argument("--dry-run", action="store_true")

    audit = sub.add_parser("audit", help="Run license audit on source registry")
    audit.add_argument("--sources", type=Path, required=True)
    audit.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: data/audits/license_audit_v001.csv)",
    )
    audit.add_argument("--audit-version", default="v001")

    args = parser.parse_args()
    if args.command == "audit":
        output = run_license_audit(
            resolve_path(args.sources),
            output_path=resolve_path(args.output) if args.output else None,
            audit_version=args.audit_version,
        )
        print(f"License audit written → {output}")
        return
    if args.command == "ingest":
        raw_dir = resolve_path(args.raw_dir)
        sources = resolve_path(args.sources)
        output = resolve_path(args.output)
        if args.dry_run:
            from banglaai_pipeline.ingest import _iter_raw_files

            count = len(_iter_raw_files(raw_dir))
            print(f"DRY RUN: would ingest {count} files from {raw_dir}")
            return
        manifest = ingest_raw_directory(
            raw_dir=raw_dir,
            sources_csv=sources,
            manifest_version=args.manifest_version,
            output_manifest=output,
        )
        print(
            f"Ingested {manifest['approved_document_count']} approved documents "
            f"→ {output}"
        )


if __name__ == "__main__":
    main()
