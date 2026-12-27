"""FastAPI application entry point for the FinBase Customer Support Assistant."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routes.chat import router as chat_router
from app.schemas.chat_schema import HealthResponse
from app.services.pipeline import get_pipeline

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Optionally run idempotent ingestion once at startup when PDFs exist in data/."""
    pipeline = get_pipeline()
    if settings.auto_ingest_on_startup:
        data_dir = settings.resolved_data_dir
        pdf_count = len(list(data_dir.glob("*.pdf"))) if data_dir.exists() else 0
        if pdf_count > 0:
            try:
                logger.info("Running startup idempotent ingestion check (%d PDFs found)...", pdf_count)
                result = pipeline.ingest_directory(force=False)
                logger.info(
                    "Startup ingestion done: indexed=%d skipped=%d removed=%d total_chunks=%d",
                    result.files_indexed,
                    result.files_skipped,
                    result.files_removed,
                    result.total_chunks_in_store,
                )
            except Exception as exc:  # pragma: no cover - defensive startup guard
                logger.warning("Startup ingestion skipped due to error: %s", exc)
        else:
            logger.info("No PDFs found in %s yet; API starting with empty index.", data_dir)
    yield


app = FastAPI(
    title="FinBase Customer Support Assistant",
    description=(
        "RAG-powered FinTech customer support API grounded in the six FinBase "
        "financial knowledge-base PDFs with verified source citations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_: Request, exc: Exception):
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred."},
    )


@app.get("/health", response_model=HealthResponse, summary="Health and index readiness probe")
def health(pipeline=Depends(get_pipeline)) -> HealthResponse:
    kb_status = pipeline.get_status()
    docs_present = sum(1 for d in kb_status.documents if d.indexed)
    return HealthResponse(
        status="ok",
        indexed_chunks=kb_status.total_chunks,
        documents_present=docs_present,
        llm_configured=kb_status.llm_configured,
    )


app.include_router(chat_router)


def _resolve_static_dir() -> Path | None:
    """Locate built React assets when running in single-container deployment mode."""
    env_dir = os.getenv("STATIC_DIR", "").strip()
    candidates = [Path(env_dir)] if env_dir else []
    candidates.append(Path("/app/static"))
    for candidate in candidates:
        if candidate.is_dir() and (candidate / "index.html").is_file():
            return candidate
    return None


STATIC_FRONTEND_DIR = _resolve_static_dir()


@app.get("/", summary="Serve React UI in single-URL mode or API welcome JSON")
def home():
    if STATIC_FRONTEND_DIR is not None:
        return FileResponse(STATIC_FRONTEND_DIR / "index.html")
    return {
        "message": "FinBase Customer Support Assistant API is running",
        "docs": "/docs",
        "health": "/health",
    }


if STATIC_FRONTEND_DIR is not None:
    assets_dir = STATIC_FRONTEND_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        if full_path.startswith(("api/", "docs", "redoc", "openapi.json", "health")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = STATIC_FRONTEND_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(STATIC_FRONTEND_DIR / "index.html")
