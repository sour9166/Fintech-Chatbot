"""Shared pytest fixtures including synthetic multi-category PDFs and a fast deterministic embedder."""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path
from typing import List

import pymupdf as fitz
import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


class HashingEmbedder:
    """Fast, offline, deterministic bag-of-words hashing embedder for unit tests."""

    model_name = "test-hashing-embedder"
    dimension = 128

    def _encode_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-zA-Z0-9%₹]+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "little") % self.dimension
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode_one(text)


SYNTHETIC_PDF_CONTENT = {
    "sample_1.pdf": (
        "FinBase Fixed Deposits Policy\n"
        "Effective Date: 01 October 2026\n\n"
        "Section 1: Fixed Deposit Tenures\n"
        "The minimum deposit amount to open a FinBase Fixed Deposit is ₹1,000. "
        "Tenures range from 7 days up to 10 years.\n\n"
        "Section 2: Interest Rates\n"
        "For a 1-year to less than 2-year tenure, regular customers earn 7.50% p.a. "
        "Senior citizens aged 60 years and above receive 8.00% p.a. for this tenure.\n"
    ),
    "sample_2.pdf": (
        "FinBase Payments and UPI Guidelines\n"
        "Effective Date: 01 October 2026\n\n"
        "Section 3: UPI Limits and PIN Reset\n"
        "The standard daily UPI transaction limit is ₹1,00,000 per account. "
        "After resetting your UPI PIN, outward UPI payments are restricted to ₹5,000 "
        "during the initial 24 hours cooling period, after which the full limit unlocks.\n\n"
        "Section 4: Auto-Reversal Timeline\n"
        "Failed UPI transactions where money is debited are automatically reversed within T+1 business days.\n"
    ),
    "sample_3.pdf": (
        "FinBase Credit Cards Policy\n"
        "Effective Date: 01 October 2026\n\n"
        "Section 5: FinBase Neo Credit Card\n"
        "Product: FinBase Neo Credit Card. Joining fee is zero and annual fee is zero. "
        "Cardholders earn 1% cashback on eligible retail transactions. GST at 18% applies to applicable fees.\n"
    ),
    "sample_4.pdf": (
        "FinBase Savings Accounts Handbook\n"
        "Effective Date: 01 October 2026\n\n"
        "Section 6: Account Balance and Interest\n"
        "The FinBase digital savings account is a zero balance account with no minimum monthly balance requirement. "
        "Savings balances earn 4.00% p.a. interest paid quarterly.\n"
    ),
    "sample_5.pdf": (
        "FinBase Personal Loans Master Policy\n"
        "Effective Date: 01 October 2026\n\n"
        "Section 21: Master Schedule of Personal Loan Fees\n"
        "Clause FB-PL-21.3: Foreclosure charge for closing a personal loan before completing 24 months "
        "is 3% of the outstanding principal plus 18% GST. After 24 months, foreclosure charge is 2% plus GST.\n"
    ),
    "sample_6.pdf": (
        "FinBase KYC Compliance and Security Policy\n"
        "Effective Date: 01 October 2026\n\n"
        "Section 8: Accepted KYC Documents\n"
        "Customers can complete KYC using Aadhaar, PAN card, Passport, Voter ID, or Driving Licence. "
        "Video KYC requires an original PAN card, working camera, and live location verification.\n\n"
        "Section 9: Fraud Reporting\n"
        "Report any unauthorized transaction immediately via the FinBase app or 24x7 helpline.\n"
    ),
}


@pytest.fixture
def synthetic_pdf_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for filename, content in SYNTHETIC_PDF_CONTENT.items():
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 60), content, fontsize=11)
        doc.save(str(data_dir / filename))
        doc.close()
    return data_dir


@pytest.fixture
def test_embedder() -> HashingEmbedder:
    return HashingEmbedder()
