"""Unit tests for grounded answer generation, citations, and safe abstention."""

from __future__ import annotations

from app.services.llm_service import INSUFFICIENT_CONTEXT_MESSAGE, LLMService, build_citations
from app.services.memory import TurnRecord, heuristic_rewrite_follow_up
from app.services.retriever import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="sample_5_p21_c0",
        text="Section 21: Foreclosure charge before completing 24 months is 3% plus 18% GST.",
        metadata={
            "source": "sample_5.pdf",
            "category": "personal_loans",
            "category_label": "Personal Loans",
            "page": 21,
            "section": "Section 21: Master Schedule of Personal Loan Fees",
            "policy_clause": "FB-PL-21.3",
            "effective_date": "01 October 2026",
        },
        score=0.82,
    )


def test_abstains_when_no_chunks_retrieved() -> None:
    svc = LLMService(api_key="")
    result = svc.generate_answer("Does FinBase offer a 30-year home loan?", chunks=[])
    assert result.grounded is False
    assert result.abstained is True
    assert result.sources == []
    assert result.answer == INSUFFICIENT_CONTEXT_MESSAGE


def test_citations_come_solely_from_chunk_metadata() -> None:
    citations = build_citations([_sample_chunk(), _sample_chunk()])
    assert len(citations) == 1
    assert citations[0].document == "sample_5.pdf"
    assert citations[0].page == 21
    assert citations[0].policy_clause == "FB-PL-21.3"
    assert citations[0].relevance_score == 0.82


def test_extractive_fallback_when_no_api_key() -> None:
    svc = LLMService(api_key="")
    result = svc.generate_answer("What is the foreclosure charge?", chunks=[_sample_chunk()])
    assert result.grounded is True
    assert result.llm_mode == "extractive_fallback"
    assert result.warning is not None
    assert "3%" in result.answer
    assert result.sources[0].document == "sample_5.pdf"


def test_mocked_llm_abstention_clears_sources() -> None:
    svc = LLMService(api_key="sk-fake-configured-key")
    svc._call_llm = lambda system_prompt, user_prompt: INSUFFICIENT_CONTEXT_MESSAGE  # type: ignore[method-assign]
    result = svc.generate_answer("Any crypto staking?", chunks=[_sample_chunk()])
    assert result.abstained is True
    assert result.grounded is False
    assert result.sources == []


def test_follow_up_heuristic_rewrite() -> None:
    rewritten = heuristic_rewrite_follow_up(
        "What about senior citizens?",
        "What is the interest rate for a 1-year fixed deposit?",
    )
    assert "1-year fixed deposit" in rewritten
    assert "senior citizens" in rewritten

    svc = LLMService(api_key="")
    out = svc.rewrite_follow_up(
        "What about senior citizens?",
        [TurnRecord(role="user", content="What is the interest rate for a 1-year fixed deposit?")],
        enable_llm_rewrite=False,
    )
    assert "1-year fixed deposit" in out
