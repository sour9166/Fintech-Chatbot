"""Integration tests for idempotent ChromaDB indexing and hybrid retrieval."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.services.pipeline import RAGPipeline
from app.services.retriever import detect_query_category
from app.services.vector_store import VectorStore


def test_detect_query_category_handles_single_and_ambiguous() -> None:
    assert detect_query_category("What is the personal loan foreclosure charge?") == "personal_loans"
    assert detect_query_category("What is the UPI limit after PIN reset?") == "payments_upi"
    assert detect_query_category("Compare savings account balance with credit card fees") is None


def test_idempotent_ingestion_and_retrieval(synthetic_pdf_dir: Path, tmp_path: Path, test_embedder) -> None:
    settings = Settings(
        data_dir=str(synthetic_pdf_dir),
        vector_db_path=str(tmp_path / "chroma"),
        min_relevance_score=0.15,
        auto_ingest_on_startup=False,
        llm_api_key="",
    )
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="test_finbase",
        embedding_model_name=test_embedder.model_name,
    )
    pipeline = RAGPipeline(settings=settings, embedder=test_embedder, vector_store=store)

    first = pipeline.ingest_directory(data_dir=synthetic_pdf_dir, force=False)
    assert first.files_found == 6
    assert first.files_indexed == 6
    assert first.files_skipped == 0
    initial_count = first.total_chunks_in_store
    assert initial_count >= 6

    # Re-running without file changes must NOT duplicate chunks.
    second = pipeline.ingest_directory(data_dir=synthetic_pdf_dir, force=False)
    assert second.files_indexed == 0
    assert second.files_skipped == 6
    assert second.total_chunks_in_store == initial_count

    # Retrieval should surface the personal loan PDF for foreclosure questions.
    result = pipeline.retriever.retrieve("personal loan foreclosure charge 24 months")
    assert result.sufficient_context is True
    assert result.chunks[0].metadata["source"] == "sample_5.pdf"
    assert "3%" in result.chunks[0].text
