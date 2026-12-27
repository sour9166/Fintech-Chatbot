"""Unit tests for section-aware and FAQ-aware chunking."""

from __future__ import annotations

from app.services.chunking import chunk_sections
from app.services.preprocessing import CleanedSection


def test_chunk_preserves_heading_and_metadata() -> None:
    section = CleanedSection(
        text="Foreclosure charge before 24 months is 3% of the outstanding principal plus 18% GST.",
        section="Section 21: Master Schedule of Personal Loan Fees",
        policy_clause="FB-PL-21.3",
        content_type="prose",
        metadata={
            "source": "sample_5.pdf",
            "category": "personal_loans",
            "category_label": "Personal Loans",
            "page": 21,
            "effective_date": "01 October 2026",
            "doc_hash": "abc123",
        },
    )
    chunks = chunk_sections([section], chunk_size=700, chunk_overlap=100)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert "Section 21: Master Schedule of Personal Loan Fees" in chunk.text
    assert "FB-PL-21.3" in chunk.text
    assert chunk.metadata["source"] == "sample_5.pdf"
    assert chunk.metadata["page"] == 21
    assert chunk.metadata["policy_clause"] == "FB-PL-21.3"


def test_faq_pairs_stay_intact() -> None:
    faq = CleanedSection(
        text=(
            "Q1: What is the minimum FD deposit?\nA1: The minimum FD deposit is ₹1,000.\n\n"
            "Q2: What is the maximum tenure?\nA2: The maximum FD tenure is 10 years."
        ),
        section="Frequently Asked Questions",
        content_type="faq",
        metadata={"source": "sample_1.pdf", "category": "fixed_deposits_wealth", "page": 10},
    )
    chunks = chunk_sections([faq], chunk_size=700, chunk_overlap=100)
    assert len(chunks) == 2
    assert "Q1:" in chunks[0].text and "A1:" in chunks[0].text
    assert "Q2:" in chunks[1].text and "A2:" in chunks[1].text
