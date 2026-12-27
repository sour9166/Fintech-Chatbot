"""Unit tests for text cleaning, financial symbol preservation, and heading extraction."""

from __future__ import annotations

from app.services.document_loader import RawPageRecord
from app.services.preprocessing import (
    clean_page_text,
    extract_policy_clause,
    normalize_currency_and_symbols,
    preprocess_pages,
)


def test_preserves_financial_symbols_and_values() -> None:
    raw = "Amount: Rs. 1,00,000 at 3.49% per month plus 18% GST within T+2 business days."
    cleaned = normalize_currency_and_symbols(raw)
    assert "₹1,00,000" in cleaned
    assert "3.49%" in cleaned
    assert "18% GST" in cleaned
    assert "T+2 business days" in cleaned


def test_removes_repeated_headers_and_page_numbers() -> None:
    pages = [
        RawPageRecord(
            text="FinBase Confidential\nSection 1: Overview\nValid rule text one.\nPage 1 of 4",
            metadata={"source": "sample_1.pdf", "page": 1, "category": "fixed_deposits_wealth"},
        ),
        RawPageRecord(
            text="FinBase Confidential\nSection 2: Rates\nValid rule text two.\nPage 2 of 4",
            metadata={"source": "sample_1.pdf", "page": 2, "category": "fixed_deposits_wealth"},
        ),
        RawPageRecord(
            text="FinBase Confidential\nSection 3: Rules\nValid rule text three.\nPage 3 of 4",
            metadata={"source": "sample_1.pdf", "page": 3, "category": "fixed_deposits_wealth"},
        ),
        RawPageRecord(
            text="FinBase Confidential\nSection 4: FAQ\nValid rule text four.\nPage 4 of 4",
            metadata={"source": "sample_1.pdf", "page": 4, "category": "fixed_deposits_wealth"},
        ),
    ]
    sections = preprocess_pages(pages)
    combined = " ".join(s.text for s in sections)
    assert "FinBase Confidential" not in combined
    assert "Page 1 of 4" not in combined
    assert "Valid rule text one." in combined
    assert any(s.section == "Section 2: Rates" for s in sections)


def test_extract_policy_clause_detects_codes() -> None:
    assert extract_policy_clause("Refer to FB-PL-21.3 for details") == "FB-PL-21.3"
    assert extract_policy_clause("Per Clause 4.2 of the agreement") == "Clause 4.2"


def test_clean_page_text_rejoins_hyphenated_words() -> None:
    raw = "Personal loan fore-\nclosure charges apply."
    cleaned = clean_page_text(raw)
    assert "foreclosure" in cleaned


def test_fixes_black_square_rupee_markdown_and_toc_links() -> None:
    raw = (
        "Table of Contents\n"
        "• [Section 1: Policy Clause 1](#section-1)\n"
        "Section 1: Limits\n"
        "Minimum deposit is **\u25a01,000** up to \u25a050,00,000. Email `support@finbase.com`."
    )
    cleaned = clean_page_text(raw)
    assert "Table of Contents" not in cleaned
    assert "#section-1" not in cleaned
    assert "₹1,000" in cleaned
    assert "₹50,00,000" in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned


def test_collapses_repeated_numbered_template_sections() -> None:
    def _tpl(n: int) -> RawPageRecord:
        return RawPageRecord(
            text=(
                f"Section {n}: Operational Standards {n}\n"
                f"Standard FB-WLTH-00{n} details customer risk profiling, asset allocation rebalancing, "
                "and SEBI compliance guidelines. All investment recommendations are generated through "
                "algorithmically determined risk suitability scores and audited periodically.\n"
                f"• Guideline {n}.1: Systematic withdrawal plan execution calendars.\n"
                f"• Guideline {n}.2: Capital gains statement generation for tax filing."
            ),
            metadata={"source": "sample_1.pdf", "page": n, "category": "fixed_deposits_wealth"},
        )

    sections = preprocess_pages([_tpl(6), _tpl(7), _tpl(8)])
    assert len(sections) == 1
    assert sections[0].section == "Section 6: Operational Standards 6"
