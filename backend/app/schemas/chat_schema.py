"""Request and response schemas for the FinBase RAG API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Customer question payload for POST /api/chat."""

    question: str = Field(..., min_length=1, max_length=1500, description="Customer question.")
    conversation_id: Optional[str] = Field(
        default="default",
        max_length=128,
        description="Session identifier for conversation memory.",
    )
    category_filter: Optional[str] = Field(
        default=None,
        description="Optional explicit category slug to restrict retrieval.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_validate(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace only.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def normalize_conversation_id(cls, value: Optional[str]) -> str:
        if not value or not value.strip():
            return "default"
        return value.strip()


class SourceReference(BaseModel):
    """Backend-verified source citation constructed solely from retrieved chunk metadata."""

    document: str
    category: str
    category_label: str
    section: str
    page: int
    policy_clause: Optional[str] = None
    effective_date: Optional[str] = None
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    snippet: str


class ChatResponse(BaseModel):
    """Structured answer returned to the customer support UI."""

    answer: str
    sources: List[SourceReference] = Field(default_factory=list)
    grounded: bool
    abstained: bool = False
    conversation_id: str
    standalone_query: str
    detected_category: Optional[str] = None
    confidence: str = Field(default="low", description="high, medium, low, or none")
    llm_mode: str = Field(default="llm", description="llm, extractive_fallback, or abstained")
    latency_ms: float = 0.0
    warning: Optional[str] = None


class IngestRequest(BaseModel):
    """Optional parameters for POST /api/ingest."""

    force: bool = Field(default=False, description="Rebuild index even if file hashes match.")


class DocumentStatus(BaseModel):
    """Index status summary for a single PDF document."""

    filename: str
    category: str
    category_label: str
    indexed: bool
    chunk_count: int
    doc_hash: Optional[str] = None
    effective_date: Optional[str] = None


class IngestResponse(BaseModel):
    """Summary returned after running the ingestion pipeline."""

    status: str
    files_found: int
    files_indexed: int
    files_skipped: int
    files_removed: int = 0
    total_chunks_added: int
    total_chunks_in_store: int
    details: List[dict] = Field(default_factory=list)


class KnowledgeBaseStatus(BaseModel):
    """Overall knowledge-base health and document inventory."""

    total_chunks: int
    embedding_model: str
    vector_db_path: str
    data_dir: str
    documents: List[DocumentStatus]
    llm_configured: bool
    llm_provider: str
    llm_model: str
    hybrid_search_enabled: bool


class HistoryMessage(BaseModel):
    role: str
    content: str
    grounded: Optional[bool] = None
    sources: List[SourceReference] = Field(default_factory=list)
    timestamp: str


class HistoryResponse(BaseModel):
    conversation_id: str
    messages: List[HistoryMessage]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    documents_present: int
    llm_configured: bool
