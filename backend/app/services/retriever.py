"""Hybrid semantic + BM25 retriever with safe category detection and relevance thresholding."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

from app.config import CATEGORY_KEYWORDS
from app.services.embeddings import EmbeddingProvider
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9%₹]+")


def _tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


def detect_query_category(query: str) -> Optional[str]:
    """Detect a single confident product category, or return None if ambiguous/multi-product."""
    lowered = f" {query.lower()} "
    matched_categories: Dict[str, int] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > 0:
            matched_categories[category] = hits

    if not matched_categories:
        return None
    if len(matched_categories) == 1:
        return next(iter(matched_categories))

    # Only filter when one category clearly dominates the matched keyword count.
    ranked = sorted(matched_categories.items(), key=lambda item: item[1], reverse=True)
    if ranked[0][1] >= ranked[1][1] + 2:
        return ranked[0][0]
    return None


@dataclass
class RetrievedChunk:
    """A single retrieved knowledge-base chunk with fused & semantic relevance scores."""

    chunk_id: str
    text: str
    metadata: dict
    score: float  # Semantic cosine similarity in [0, 1]
    fused_score: float = 0.0
    retrieval_method: str = "vector"


@dataclass
class RetrievalResult:
    """Full output of the retrieval stage."""

    chunks: List[RetrievedChunk] = field(default_factory=list)
    detected_category: Optional[str] = None
    applied_filter: Optional[str] = None
    top_score: float = 0.0
    sufficient_context: bool = False


class HybridRetriever:
    """Retrieves relevant FinBase chunks using ChromaDB vectors + optional BM25 RRF fusion."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        top_k: int = 4,
        min_relevance_score: float = 0.32,
        enable_hybrid: bool = True,
        enable_category_filter: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.min_relevance_score = min_relevance_score
        self.enable_hybrid = enable_hybrid
        self.enable_category_filter = enable_category_filter

        self._bm25: Optional[BM25Okapi] = None
        self._bm25_corpus: List[Dict] = []
        self.refresh_lexical_index()

    def refresh_lexical_index(self) -> None:
        """Rebuild the lightweight BM25 index from the persistent vector store."""
        corpus = self.vector_store.get_all_chunks()
        self._bm25_corpus = corpus
        if not corpus or not self.enable_hybrid:
            self._bm25 = None
            return
        tokenized = [_tokenize(item["text"]) for item in corpus]
        if any(tokenized):
            self._bm25 = BM25Okapi(tokenized)
            logger.info("BM25 lexical index built over %d chunks.", len(corpus))
        else:
            self._bm25 = None

    def _bm25_search(
        self,
        query: str,
        limit: int,
        category_filter: Optional[str] = None,
    ) -> List[Dict]:
        if self._bm25 is None or not self._bm25_corpus:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        hits: List[Dict] = []
        for idx in ranked_indices:
            bm25_score = float(scores[idx])
            if bm25_score <= 0.0:
                break
            item = self._bm25_corpus[idx]
            if category_filter and item["metadata"].get("category") != category_filter:
                continue
            hits.append(
                {
                    "id": item["id"],
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "bm25_score": bm25_score,
                }
            )
            if len(hits) >= limit:
                break
        return hits

    @staticmethod
    def _reciprocal_rank_fusion(
        vector_hits: List[Dict],
        bm25_hits: List[Dict],
        k_rrf: int = 60,
    ) -> List[RetrievedChunk]:
        """Combine vector and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
        merged: Dict[str, dict] = {}

        for rank, hit in enumerate(vector_hits, start=1):
            cid = hit["id"]
            entry = merged.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "text": hit["text"],
                    "metadata": hit["metadata"],
                    "score": float(hit.get("score", 0.0)),
                    "rrf": 0.0,
                    "methods": set(),
                },
            )
            entry["rrf"] += 1.0 / (k_rrf + rank)
            entry["methods"].add("vector")

        for rank, hit in enumerate(bm25_hits, start=1):
            cid = hit["id"]
            entry = merged.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "text": hit["text"],
                    "metadata": hit["metadata"],
                    "score": 0.0,
                    "rrf": 0.0,
                    "methods": set(),
                },
            )
            entry["rrf"] += 0.8 / (k_rrf + rank)
            entry["methods"].add("bm25")

        ranked = sorted(merged.values(), key=lambda item: (item["rrf"], item["score"]), reverse=True)
        return [
            RetrievedChunk(
                chunk_id=item["chunk_id"],
                text=item["text"],
                metadata=item["metadata"],
                score=round(item["score"], 4),
                fused_score=round(item["rrf"], 5),
                retrieval_method="+".join(sorted(item["methods"])),
            )
            for item in ranked
        ]

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        category_filter: Optional[str] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalResult:
        """Retrieve relevant document chunks for a customer query."""
        cleaned_query = " ".join(query.strip().split())
        if not cleaned_query or self.vector_store.count() == 0:
            return RetrievalResult()

        k = top_k or self.top_k
        threshold = self.min_relevance_score if min_score is None else min_score

        detected = detect_query_category(cleaned_query)
        applied_filter = category_filter or (detected if self.enable_category_filter else None)

        query_embedding = self.embedder.embed_query(cleaned_query)
        candidate_k = max(k * 2, 8)

        vector_hits = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=candidate_k,
            category_filter=applied_filter,
        )

        # If a heuristic category filter returned weak results, fall back to unrestricted search
        # so multi-product or weirdly phrased queries never miss the right document.
        best_filtered_score = max((h["score"] for h in vector_hits), default=0.0)
        if applied_filter and not category_filter and best_filtered_score < threshold:
            unfiltered_hits = self.vector_store.query(
                query_embedding=query_embedding,
                top_k=candidate_k,
                category_filter=None,
            )
            best_unfiltered = max((h["score"] for h in unfiltered_hits), default=0.0)
            if best_unfiltered > best_filtered_score:
                vector_hits = unfiltered_hits
                applied_filter = None

        if self.enable_hybrid and self._bm25 is not None:
            bm25_hits = self._bm25_search(
                query=cleaned_query,
                limit=candidate_k,
                category_filter=applied_filter,
            )
            # Backfill semantic scores for BM25-only hits so threshold gating remains accurate.
            vector_score_map = {h["id"]: h["score"] for h in vector_hits}
            if any(h["id"] not in vector_score_map for h in bm25_hits):
                all_vector_hits = self.vector_store.query(
                    query_embedding=query_embedding,
                    top_k=min(max(candidate_k * 3, 20), self.vector_store.count()),
                    category_filter=None,
                )
                for vh in all_vector_hits:
                    vector_score_map[vh["id"]] = vh["score"]
                for vh in vector_hits:
                    vh["score"] = vector_score_map.get(vh["id"], vh["score"])

            candidates = self._reciprocal_rank_fusion(vector_hits, bm25_hits)
            for cand in candidates:
                if cand.score == 0.0 and cand.chunk_id in vector_score_map:
                    cand.score = round(vector_score_map[cand.chunk_id], 4)
        else:
            candidates = [
                RetrievedChunk(
                    chunk_id=h["id"],
                    text=h["text"],
                    metadata=h["metadata"],
                    score=h["score"],
                    fused_score=h["score"],
                    retrieval_method="vector",
                )
                for h in vector_hits
            ]

        # Apply relevance threshold gating — never forward irrelevant chunks to the LLM.
        top_score = max((c.score for c in candidates), default=0.0)
        qualified = [c for c in candidates if c.score >= threshold][:k]

        if not qualified:
            return RetrievalResult(
                chunks=[],
                detected_category=detected,
                applied_filter=applied_filter,
                top_score=round(top_score, 4),
                sufficient_context=False,
            )

        return RetrievalResult(
            chunks=qualified,
            detected_category=detected,
            applied_filter=applied_filter,
            top_score=round(top_score, 4),
            sufficient_context=True,
        )
