"""CLI script to ingest FinBase PDFs into the persistent ChromaDB vector store.

Usage:
    python ingest.py
    python ingest.py --force
    python ingest.py --dir ./data --chunk-size 700 --chunk-overlap 100
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from app.config import get_settings
from app.services.pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FinBase knowledge-base PDFs into ChromaDB.")
    parser.add_argument("--dir", type=str, default=None, help="Directory containing PDF files.")
    parser.add_argument("--force", action="store_true", help="Drop existing index and re-index all PDFs.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override chunk size (chars).")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Override chunk overlap (chars).")
    args = parser.parse_args()

    settings = get_settings()
    pipeline = RAGPipeline(settings=settings)
    data_dir = Path(args.dir).resolve() if args.dir else settings.resolved_data_dir

    result = pipeline.ingest_directory(
        data_dir=data_dir,
        force=args.force,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print("\n=== FinBase Ingestion Summary ===")
    print(f"Data directory     : {data_dir}")
    print(f"Status             : {result.status}")
    print(f"PDF files found    : {result.files_found}")
    print(f"Files indexed      : {result.files_indexed}")
    print(f"Files skipped      : {result.files_skipped}")
    print(f"Files removed      : {result.files_removed}")
    print(f"Chunks added       : {result.total_chunks_added}")
    print(f"Total chunks stored: {result.total_chunks_in_store}")
    for detail in result.details:
        print(f"  - {detail['file']}: {detail['action']} ({detail['chunks']} chunks)")


if __name__ == "__main__":
    main()
