"""End-to-end RAG ingestion and query orchestration pipeline."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from app.config import DOCUMENT_CATEGORIES, Settings, get_document_category, get_settings
from app.schemas.chat_schema import (
    ChatResponse,
    DocumentStatus,
    IngestResponse,
    KnowledgeBaseStatus,
)
from app.services.chunking import chunk_sections
from app.services.document_loader import compute_file_hash, load_pdf
from app.services.embeddings import EmbeddingProvider, get_embedder
from app.services.llm_service import LLMService
from app.services.memory import ConversationMemory
from app.services.preprocessing import preprocess_pages
from app.services.retriever import HybridRetriever
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


def classify_confidence(top_score: float, sufficient: bool) -> str:
    if not sufficient:
        return "none"
    if top_score >= 0.65:
        return "high"
    if top_score >= 0.45:
        return "medium"
    return "low"


class RAGPipeline:
    """Coordinates document ingestion, hybrid retrieval, memory, and grounded LLM generation."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[EmbeddingProvider] = None,
        llm_service: Optional[LLMService] = None,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings.embedding_model)
        self.vector_store = vector_store or VectorStore(
            persist_dir=self.settings.resolved_vector_db_path,
            collection_name=self.settings.chroma_collection_name,
            embedding_model_name=self.settings.embedding_model,
        )
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            top_k=self.settings.top_k,
            min_relevance_score=self.settings.min_relevance_score,
            enable_hybrid=self.settings.enable_hybrid_search,
            enable_category_filter=self.settings.enable_category_filter,
        )
        self.llm_service = llm_service or LLMService(
            provider=self.settings.llm_provider,
            api_key=self.settings.llm_api_key,
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_output_tokens=self.settings.llm_max_output_tokens,
            timeout_seconds=self.settings.llm_timeout_seconds,
            openai_compat_base_url=self.settings.openai_compat_base_url,
        )
        self.memory = ConversationMemory(max_turns=self.settings.max_history_turns)
        self._ingest_lock = threading.Lock()

    def ingest_directory(
        self,
        data_dir: Optional[Path] = None,
        force: bool = False,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> IngestResponse:
        """Idempotently ingest all PDFs in data_dir using SHA-256 hash checks."""
        target_dir = Path(data_dir or self.settings.resolved_data_dir).resolve()
        c_size = chunk_size or self.settings.chunk_size
        c_overlap = chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap

        with self._ingest_lock:
            target_dir.mkdir(parents=True, exist_ok=True)
            pdf_files = sorted(target_dir.glob("*.pdf"))
            if force:
                self.vector_store.reset()
                existing_hashes: Dict[str, str] = {}
            else:
                existing_hashes = self.vector_store.get_indexed_document_hashes()

            current_names = {p.name for p in pdf_files}
            removed_count = 0
            details: List[dict] = []

            # Remove chunks belonging to PDFs that were deleted from disk.
            for indexed_name in list(existing_hashes.keys()):
                if indexed_name not in current_names:
                    self.vector_store.delete_document(indexed_name)
                    removed_count += 1
                    details.append({"file": indexed_name, "action": "removed", "chunks": 0})

            indexed_count = 0
            skipped_count = 0
            total_chunks_added = 0

            for pdf_path in pdf_files:
                file_hash = compute_file_hash(pdf_path)
                if not force and existing_hashes.get(pdf_path.name) == file_hash:
                    skipped_count += 1
                    details.append({"file": pdf_path.name, "action": "skipped_unchanged", "chunks": 0})
                    continue

                # Replace stale chunks if document changed.
                if pdf_path.name in existing_hashes:
                    self.vector_store.delete_document(pdf_path.name)

                raw_pages = load_pdf(pdf_path)
                cleaned_sections = preprocess_pages(raw_pages)
                chunks = chunk_sections(
                    cleaned_sections,
                    chunk_size=c_size,
                    chunk_overlap=c_overlap,
                )
                if not chunks:
                    details.append({"file": pdf_path.name, "action": "no_extractable_text", "chunks": 0})
                    continue

                embeddings = self.embedder.embed_documents([c.text for c in chunks])
                added = self.vector_store.upsert_chunks(chunks, embeddings)
                total_chunks_added += added
                indexed_count += 1
                details.append({"file": pdf_path.name, "action": "indexed", "chunks": added})

            # Keep BM25 lexical index synchronized with ChromaDB.
            self.retriever.refresh_lexical_index()

            status = "ok" if pdf_files else "no_documents"
            return IngestResponse(
                status=status,
                files_found=len(pdf_files),
                files_indexed=indexed_count,
                files_skipped=skipped_count,
                files_removed=removed_count,
                total_chunks_added=total_chunks_added,
                total_chunks_in_store=self.vector_store.count(),
                details=details,
            )

    def answer_question(
        self,
        question: str,
        conversation_id: str = "default",
        category_filter: Optional[str] = None,
    ) -> ChatResponse:
        """Run the full query pipeline: rewrite -> retrieve -> threshold -> grounded LLM -> citations."""
        start = time.perf_counter()

        history = self.memory.get_history(conversation_id)
        standalone_query = self.llm_service.rewrite_follow_up(
            question=question,
            history=history,
            enable_llm_rewrite=self.settings.enable_query_rewriting,
        )

        # If the knowledge base is empty, communicate that transparently.
        if self.vector_store.count() == 0:
            latency_ms = round((time.perf_counter() - start) * 1000, 1)
            msg = (
                "The FinBase knowledge base has not been indexed yet. "
                "Please place sample_1.pdf through sample_6.pdf inside backend/data/ and run ingestion."
            )
            return ChatResponse(
                answer=msg,
                sources=[],
                grounded=False,
                abstained=True,
                conversation_id=conversation_id,
                standalone_query=standalone_query,
                detected_category=None,
                confidence="none",
                llm_mode="abstained",
                latency_ms=latency_ms,
                warning="Knowledge base index is empty.",
            )

        retrieval = self.retriever.retrieve(
            query=standalone_query,
            top_k=self.settings.top_k,
            category_filter=category_filter,
        )

        generation = self.llm_service.generate_answer(
            question=standalone_query,
            chunks=retrieval.chunks if retrieval.sufficient_context else [],
        )

        # Save turn to session memory for follow-up disambiguation.
        self.memory.add_user_message(conversation_id, question)
        self.memory.add_assistant_message(
            conversation_id=conversation_id,
            answer=generation.answer,
            grounded=generation.grounded,
            sources=generation.sources,
        )

        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            "Chat query processed | conv=%s | category=%s | top_score=%.3f | grounded=%s | mode=%s | latency=%.1fms",
            conversation_id,
            retrieval.applied_filter or "all",
            retrieval.top_score,
            generation.grounded,
            generation.llm_mode,
            latency_ms,
        )

        return ChatResponse(
            answer=generation.answer,
            sources=generation.sources,
            grounded=generation.grounded,
            abstained=generation.abstained,
            conversation_id=conversation_id,
            standalone_query=standalone_query,
            detected_category=retrieval.applied_filter or retrieval.detected_category,
            confidence=classify_confidence(retrieval.top_score, retrieval.sufficient_context and not generation.abstained),
            llm_mode=generation.llm_mode,
            latency_ms=latency_ms,
            warning=generation.warning,
        )

    def get_status(self) -> KnowledgeBaseStatus:
        """Return inventory of expected and indexed FinBase documents plus runtime settings."""
        stats = self.vector_store.get_document_stats()
        all_names = sorted(set(DOCUMENT_CATEGORIES.keys()) | set(stats.keys()))
        documents: List[DocumentStatus] = []

        for name in all_names:
            cat, label = get_document_category(name)
            entry = stats.get(name)
            documents.append(
                DocumentStatus(
                    filename=name,
                    category=entry["category"] if entry else cat,
                    category_label=entry["category_label"] if entry else label,
                    indexed=entry is not None,
                    chunk_count=int(entry["chunk_count"]) if entry else 0,
                    doc_hash=entry["doc_hash"] if entry else None,
                    effective_date=entry["effective_date"] if entry else None,
                )
            )

        return KnowledgeBaseStatus(
            total_chunks=self.vector_store.count(),
            embedding_model=self.settings.embedding_model,
            vector_db_path=str(self.settings.resolved_vector_db_path),
            data_dir=str(self.settings.resolved_data_dir),
            documents=documents,
            llm_configured=self.llm_service.is_configured,
            llm_provider=self.settings.llm_provider,
            llm_model=self.settings.llm_model,
            hybrid_search_enabled=self.settings.enable_hybrid_search,
        )


_pipeline_instance: Optional[RAGPipeline] = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> RAGPipeline:
    """Return the shared FastAPI RAGPipeline singleton."""
    global _pipeline_instance
    if _pipeline_instance is None:
        with _pipeline_lock:
            if _pipeline_instance is None:
                _pipeline_instance = RAGPipeline()
    return _pipeline_instance
