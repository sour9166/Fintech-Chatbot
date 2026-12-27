"""Application configuration and FinBase dataset metadata."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent

# Official mapping of the six FinBase knowledge-base PDFs.
DOCUMENT_CATEGORIES: Dict[str, Dict[str, str]] = {
    "sample_1.pdf": {
        "category": "fixed_deposits_wealth",
        "label": "Fixed Deposits & Wealth Products",
    },
    "sample_2.pdf": {
        "category": "payments_upi",
        "label": "Payments, UPI & Refund Settlement",
    },
    "sample_3.pdf": {
        "category": "credit_cards",
        "label": "Credit Cards",
    },
    "sample_4.pdf": {
        "category": "savings_banking",
        "label": "Savings Accounts & Banking Operations",
    },
    "sample_5.pdf": {
        "category": "personal_loans",
        "label": "Personal Loans",
    },
    "sample_6.pdf": {
        "category": "kyc_security",
        "label": "KYC, Compliance & Security",
    },
}

CATEGORY_LABELS: Dict[str, str] = {
    info["category"]: info["label"] for info in DOCUMENT_CATEGORIES.values()
}

# Keyword heuristics used ONLY to optionally bias metadata filtering when a
# customer query clearly targets a single product category. Multi-product or
# ambiguous queries fall back to unrestricted search across all documents.
CATEGORY_KEYWORDS: Dict[str, tuple[str, ...]] = {
    "fixed_deposits_wealth": (
        "fixed deposit",
        "fd ",
        "fd?",
        "fd.",
        "senior citizen fd",
        "term deposit",
        "recurring deposit",
        "premature withdrawal",
        "compounding",
        "wealth product",
        "auto-renewal",
        "tds on fd",
    ),
    "payments_upi": (
        "upi",
        "auto-reversal",
        "failed transaction",
        "refund settlement",
        "pin reset",
        "cooling period",
        "imps",
        "neft",
        "rtgs",
        "chargeback",
        "utr",
        "payment reversal",
        "t+1",
        "t+2",
    ),
    "credit_cards": (
        "credit card",
        "neo card",
        "cashback",
        "annual fee",
        "joining fee",
        "reward point",
        "credit limit",
        "minimum amount due",
        "billing cycle",
        "card replacement",
        "forex markup",
        "late payment fee",
    ),
    "savings_banking": (
        "savings account",
        "zero balance",
        "minimum balance",
        "amb ",
        "average monthly balance",
        "debit card",
        "cheque book",
        "atm withdrawal",
        "passbook",
        "account closure",
        "dormant account",
        "sweep-in",
    ),
    "personal_loans": (
        "personal loan",
        "foreclosure",
        "prepayment",
        "part-prepayment",
        "emi",
        "processing fee",
        "apr",
        "loan tenure",
        "bounce charge",
        "disbursal",
        "sanction",
        "cooling-off period",
    ),
    "kyc_security": (
        "kyc",
        "video kyc",
        "v-kyc",
        "ckyc",
        "ovd",
        "aadhaar",
        "pan card",
        "re-kyc",
        "fraud",
        "phishing",
        "unauthorised transaction",
        "unauthorized transaction",
        "two-factor",
        "sim swap",
        "nominee",
        "compliance",
    ),
}


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_provider: str = Field(default="gemini")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="gemini-3.5-flash-lite")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_output_tokens: int = Field(default=650, ge=64, le=4096)
    llm_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    openai_compat_base_url: str = Field(default="https://api.openai.com/v1")

    # Embedding & vector store
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    vector_db_path: str = Field(default="./vector_store")
    chroma_collection_name: str = Field(default="finbase_kb")
    data_dir: str = Field(default="./data")

    # Chunking
    chunk_size: int = Field(default=700, ge=200, le=3000)
    chunk_overlap: int = Field(default=100, ge=0, le=600)

    # Retrieval
    top_k: int = Field(default=4, ge=1, le=20)
    min_relevance_score: float = Field(default=0.50, ge=0.0, le=1.0)
    enable_hybrid_search: bool = Field(default=True)
    enable_category_filter: bool = Field(default=True)

    # Conversation memory
    max_history_turns: int = Field(default=6, ge=1, le=20)
    enable_query_rewriting: bool = Field(default=True)

    # App & CORS
    app_env: str = Field(default="development")
    frontend_url: str = Field(default="http://localhost:5173")
    auto_ingest_on_startup: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (BACKEND_DIR / path).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_vector_db_path(self) -> Path:
        return self.resolve_path(self.vector_db_path)

    @property
    def allowed_origins(self) -> list[str]:
        origins = [o.strip() for o in self.frontend_url.split(",") if o.strip()]
        if self.app_env.lower() == "development":
            for local in ("http://localhost:5173", "http://127.0.0.1:5173"):
                if local not in origins:
                    origins.append(local)
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_document_category(filename: str) -> tuple[str, str]:
    """Return (category_slug, category_label) for a PDF filename."""
    key = Path(filename).name.lower()
    if key in DOCUMENT_CATEGORIES:
        info = DOCUMENT_CATEGORIES[key]
        return info["category"], info["label"]
    return "general", "General Banking"
