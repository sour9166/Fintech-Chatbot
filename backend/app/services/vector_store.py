"""Persistent ChromaDB vector store with idempotent SHA-256 document indexing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.services.chunking import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages persistent storage, idempotent upserts, and similarity search in ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "finbase_kb",
        embedding_model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.persist_dir = Path(persist_dir).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model_name,
            },
        )

    def count(self) -> int:
        """Return total number of stored chunks."""
        return int(self._collection.count())

    def get_indexed_document_hashes(self) -> Dict[str, str]:
        """Return mapping of {source_filename: doc_hash} currently stored in ChromaDB."""
        if self.count() == 0:
            return {}
        data = self._collection.get(include=["metadatas"])
        hashes: Dict[str, str] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            source = meta.get("source")
            doc_hash = meta.get("doc_hash")
            if source and doc_hash:
                hashes[source] = doc_hash
        return hashes

    def get_document_stats(self) -> Dict[str, Dict[str, Any]]:
        """Aggregate chunk counts, hashes, and effective dates per source PDF."""
        if self.count() == 0:
            return {}
        data = self._collection.get(include=["metadatas"])
        stats: Dict[str, Dict[str, Any]] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            source = meta.get("source", "unknown.pdf")
            entry = stats.setdefault(
                source,
                {
                    "chunk_count": 0,
                    "doc_hash": meta.get("doc_hash", ""),
                    "category": meta.get("category", "general"),
                    "category_label": meta.get("category_label", "General Banking"),
                    "effective_date": meta.get("effective_date", ""),
                },
            )
            entry["chunk_count"] += 1
        return stats

    def delete_document(self, source: str) -> None:
        """Delete all existing chunks belonging to a given source filename."""
        existing = self._collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
            logger.info("Deleted %d stale chunks for %s", len(ids), source)

    def reset(self) -> None:
        """Drop and recreate the ChromaDB collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model_name,
            },
        )
        logger.info("Reset ChromaDB collection '%s'", self.collection_name)

    def upsert_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> int:
        """Insert or update chunks and their precomputed embeddings in batches."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and embeddings ({len(embeddings)})."
            )

        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embeddings = embeddings[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                metadatas=[c.metadata for c in batch_chunks],
                embeddings=batch_embeddings,
            )
        return len(chunks)

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Fetch all stored chunks (used to build the in-memory BM25 lexical index)."""
        if self.count() == 0:
            return []
        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        return [
            {"id": cid, "text": doc, "metadata": meta or {}}
            for cid, doc, meta in zip(ids, docs, metas)
        ]

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 4,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Run cosine similarity search and convert Chroma distance into a [0, 1] similarity score."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if category_filter:
            kwargs["where"] = {"category": category_filter}

        try:
            results = self._collection.query(**kwargs)
        except Exception as exc:
            # Handle cases where category filter matches fewer/zero docs cleanly.
            if category_filter:
                logger.warning(
                    "Filtered query failed for category='%s' (%s); retrying unfiltered.",
                    category_filter,
                    exc,
                )
                kwargs.pop("where", None)
                results = self._collection.query(**kwargs)
            else:
                raise

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        hits: List[Dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            # With hnsw:space=cosine, Chroma returns cosine distance in [0, 2].
            # Similarity = 1 - distance, clamped to [0, 1].
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                {
                    "id": cid,
                    "text": doc,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "score": round(similarity, 4),
                }
            )
        return hits
