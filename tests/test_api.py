"""End-to-end FastAPI endpoint tests using TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.services import pipeline as pipeline_module
from app.services.pipeline import RAGPipeline
from app.services.vector_store import VectorStore


def _build_test_client(synthetic_pdf_dir: Path, tmp_path: Path, test_embedder) -> TestClient:
    settings = Settings(
        data_dir=str(synthetic_pdf_dir),
        vector_db_path=str(tmp_path / "api_chroma"),
        min_relevance_score=0.15,
        auto_ingest_on_startup=False,
        llm_api_key="",
    )
    store = VectorStore(
        persist_dir=tmp_path / "api_chroma",
        collection_name="test_api_collection",
        embedding_model_name=test_embedder.model_name,
    )
    custom_pipeline = RAGPipeline(settings=settings, embedder=test_embedder, vector_store=store)
    custom_pipeline.ingest_directory(data_dir=synthetic_pdf_dir, force=True)

    from app.routes import chat as chat_route
    from app import main as main_module

    app.dependency_overrides[pipeline_module.get_pipeline] = lambda: custom_pipeline
    app.dependency_overrides[chat_route.get_pipeline] = lambda: custom_pipeline
    app.dependency_overrides[main_module.get_pipeline] = lambda: custom_pipeline
    # Don't run production lifespan auto-ingest against backend/data/ during unit tests.
    return TestClient(app, raise_server_exceptions=True)


def test_chat_ingest_status_and_history_endpoints(synthetic_pdf_dir: Path, tmp_path: Path, test_embedder) -> None:
    client = _build_test_client(synthetic_pdf_dir, tmp_path, test_embedder)
    try:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["total_chunks"] >= 6

        # Empty question must fail validation.
        bad_resp = client.post("/api/chat", json={"question": "   ", "conversation_id": "s1"})
        assert bad_resp.status_code == 422

        # Grounded question returns answer + verified source citations.
        chat_resp = client.post(
            "/api/chat",
            json={"question": "What is the personal loan foreclosure charge?", "conversation_id": "s1"},
        )
        assert chat_resp.status_code == 200
        data = chat_resp.json()
        assert data["grounded"] is True
        assert data["sources"][0]["document"] == "sample_5.pdf"

        # History endpoint stores conversation turns.
        hist_resp = client.get("/api/history/s1")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()["messages"]) == 2

        # Reset history clears the session.
        del_resp = client.delete("/api/history/s1")
        assert del_resp.status_code == 200
        assert del_resp.json()["cleared"] is True
        assert client.get("/api/history/s1").json()["messages"] == []
    finally:
        app.dependency_overrides.clear()
