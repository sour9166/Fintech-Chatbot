"""API routes for chat, ingestion, status, and conversation history."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    HistoryMessage,
    HistoryResponse,
    IngestRequest,
    IngestResponse,
    KnowledgeBaseStatus,
)
from app.services.pipeline import RAGPipeline, get_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["FinBase RAG Assistant"])


@router.post("/chat", response_model=ChatResponse, summary="Ask a grounded FinBase support question")
def chat_endpoint(
    payload: ChatRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> ChatResponse:
    """Process a customer question through retrieval, grounding, and verified citation assembly."""
    try:
        return pipeline.answer_question(
            question=payload.question,
            conversation_id=payload.conversation_id or "default",
            category_filter=payload.category_filter,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled error in /api/chat")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process your question right now. Please try again shortly.",
        ) from exc


@router.post("/ingest", response_model=IngestResponse, summary="Index or refresh FinBase PDF documents")
def ingest_endpoint(
    payload: IngestRequest = IngestRequest(),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    """Run idempotent PDF ingestion (uses SHA-256 hashes unless force=true)."""
    try:
        return pipeline.ingest_directory(force=payload.force)
    except Exception as exc:
        logger.exception("Unhandled error in /api/ingest")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {exc}",
        ) from exc


@router.get("/status", response_model=KnowledgeBaseStatus, summary="Inspect indexed documents and configuration")
def status_endpoint(pipeline: RAGPipeline = Depends(get_pipeline)) -> KnowledgeBaseStatus:
    """Return knowledge-base chunk counts, document inventory, and LLM status."""
    return pipeline.get_status()


@router.get(
    "/history/{conversation_id}",
    response_model=HistoryResponse,
    summary="Fetch conversation history for a session",
)
def get_history_endpoint(
    conversation_id: str,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> HistoryResponse:
    records = pipeline.memory.get_history(conversation_id)
    return HistoryResponse(
        conversation_id=conversation_id,
        messages=[
            HistoryMessage(
                role=r.role,
                content=r.content,
                grounded=r.grounded,
                sources=r.sources,
                timestamp=r.timestamp,
            )
            for r in records
        ],
    )


@router.delete(
    "/history/{conversation_id}",
    summary="Reset conversation history for a session",
)
def clear_history_endpoint(
    conversation_id: str,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> dict:
    cleared = pipeline.memory.clear(conversation_id)
    return {"conversation_id": conversation_id, "cleared": cleared}
