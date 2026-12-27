"""Sentence Transformers embedding service with lazy singleton loading."""

from __future__ import annotations

import logging
import threading
from typing import List, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol so tests can inject deterministic embeddings without downloading weights."""

    model_name: str
    dimension: int

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        ...

    def embed_query(self, text: str) -> List[float]:
        ...


class SentenceTransformerEmbedder:
    """Lazy-loaded SentenceTransformer wrapper using normalized cosine-ready vectors."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._dimension: int | None = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            logger.info("Loading embedding model: %s", self.model_name)
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            dim_fn = getattr(model, "get_embedding_dimension", model.get_sentence_embedding_dimension)
            self._dimension = int(dim_fn())
            self._model = model
            logger.info(
                "Embedding model '%s' ready (dim=%d)", self.model_name, self._dimension
            )
            return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        return self._dimension or 0

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> List[float]:
        model = self._load_model()
        vector = model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


_embedder_cache: dict[str, SentenceTransformerEmbedder] = {}
_cache_lock = threading.Lock()


def get_embedder(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformerEmbedder:
    """Return a cached embedder singleton for the requested model name."""
    with _cache_lock:
        if model_name not in _embedder_cache:
            _embedder_cache[model_name] = SentenceTransformerEmbedder(model_name=model_name)
        return _embedder_cache[model_name]
