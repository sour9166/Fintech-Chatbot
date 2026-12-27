"""Unit tests for PDF loading and metadata preservation."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from app.services.document_loader import compute_file_hash, load_all_pdfs, load_pdf


def test_load_all_six_synthetic_pdfs(synthetic_pdf_dir: Path) -> None:
    records = load_all_pdfs(synthetic_pdf_dir)
    assert len(records) == 6
    sources = {r.metadata["source"] for r in records}
    assert sources == {f"sample_{i}.pdf" for i in range(1, 7)}

    fd_record = next(r for r in records if r.metadata["source"] == "sample_1.pdf")
    assert fd_record.metadata["category"] == "fixed_deposits_wealth"
    assert fd_record.metadata["page"] == 1
    assert "01 October 2026" in fd_record.metadata["effective_date"]
    assert "1,000" in fd_record.text


def test_load_pdf_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "missing.pdf")


def test_file_hash_is_stable_and_sensitive(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_1.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Version 1")
    doc.save(str(pdf_path))
    doc.close()
    h1 = compute_file_hash(pdf_path)

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Version 2")
    doc.save(str(pdf_path))
    doc.close()
    h2 = compute_file_hash(pdf_path)

    assert len(h1) == 64
    assert h1 != h2
