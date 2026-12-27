"""PDF loading and structured table extraction using PyMuPDF (fitz)."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pymupdf as fitz  # PyMuPDF

from app.config import get_document_category

logger = logging.getLogger(__name__)

EFFECTIVE_DATE_PATTERN = re.compile(
    r"(?:effective(?:\s+from|\s+date)?|w\.e\.f\.?|valid\s+from)\s*[:\-]?\s*"
    r"([0-9]{1,2}\s+[A-Za-z]{3,9},?\s+[0-9]{4}|[A-Za-z]{3,9}\s+[0-9]{1,2},?\s+[0-9]{4}|[0-9]{1,2}[/\-][0-9]{1,2}[/\-][0-9]{2,4})",
    re.IGNORECASE,
)


@dataclass
class RawPageRecord:
    """Extracted content and source metadata for a single PDF page."""

    text: str
    tables_text: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def combined_text(self) -> str:
        """Return page prose combined with formatted table representations."""
        if not self.tables_text:
            return self.text
        joined_tables = "\n\n".join(self.tables_text)
        if not self.text.strip():
            return joined_tables
        return f"{self.text}\n\n[STRUCTURED TABLES]\n{joined_tables}"


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file for idempotent vector indexing."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _detect_effective_date(text: str) -> Optional[str]:
    """Extract an effective date string if present in the document header/intro."""
    match = EFFECTIVE_DATE_PATTERN.search(text)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    return None


def _format_table_rows(rows: List[List[Optional[str]]]) -> Optional[str]:
    """Convert a PyMuPDF extracted table matrix into retrieval-friendly key: value lines.

    Example output:
        Row 1: Product: FinBase Neo Credit Card | Joining Fee: Zero | Cashback: 1%
    """
    cleaned_rows: List[List[str]] = []
    for row in rows:
        if not row:
            continue
        cells = [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return None

    headers = cleaned_rows[0]
    # If the header row is mostly empty, fall back to pipe-separated rows.
    non_empty_headers = sum(1 for h in headers if h)
    formatted_lines: List[str] = []

    if non_empty_headers >= max(1, len(headers) // 2):
        for data_row in cleaned_rows[1:]:
            pairs = []
            for idx, cell in enumerate(data_row):
                if not cell:
                    continue
                header = headers[idx] if idx < len(headers) and headers[idx] else f"Col {idx + 1}"
                pairs.append(f"{header}: {cell}")
            if pairs:
                formatted_lines.append(" | ".join(pairs))
    else:
        for row in cleaned_rows:
            formatted_lines.append(" | ".join(c for c in row if c))

    if not formatted_lines:
        return None
    return "\n".join(formatted_lines)


def _extract_tables_from_page(page: fitz.Page) -> List[str]:
    """Extract structured tables from a PyMuPDF page when bordered table lines exist."""
    tables_output: List[str] = []
    if not hasattr(page, "find_tables"):
        return tables_output

    # Fast pre-filter: bordered PDF tables contain vector ruling lines/cells (>= 4 drawings).
    # Skipping pure prose/FAQ pages avoids spending ~2s/page scanning empty grids.
    try:
        if len(page.get_drawings()) < 4:
            return tables_output
    except Exception:
        pass

    try:
        table_finder = page.find_tables(strategy="lines_strict")
        tables = getattr(table_finder, "tables", []) or []
    except Exception as exc:  # pragma: no cover - defensive for malformed PDFs
        logger.debug("Table extraction skipped on page %s: %s", page.number + 1, exc)
        return tables_output

    for table in tables:
        try:
            rows = table.extract()
            formatted = _format_table_rows(rows)
            if formatted:
                tables_output.append(formatted)
        except Exception as exc:  # pragma: no cover
            logger.debug("Skipping malformed table on page %s: %s", page.number + 1, exc)

    return tables_output


def load_pdf(file_path: str | Path) -> List[RawPageRecord]:
    """Load a single PDF into page-level structured records with metadata."""
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {path.name}")

    filename = path.name
    category, category_label = get_document_category(filename)
    doc_hash = compute_file_hash(path)

    records: List[RawPageRecord] = []
    effective_date: Optional[str] = None

    with fitz.open(str(path)) as document:
        total_pages = len(document)
        for page_index, page in enumerate(document):
            raw_text = page.get_text("text") or ""
            tables_text = _extract_tables_from_page(page)

            # Look for effective date in the first two pages.
            if effective_date is None and page_index < 2:
                effective_date = _detect_effective_date(raw_text)

            metadata = {
                "source": filename,
                "category": category,
                "category_label": category_label,
                "page": page_index + 1,
                "total_pages": total_pages,
                "doc_hash": doc_hash,
                "effective_date": effective_date or "",
            }
            records.append(
                RawPageRecord(
                    text=raw_text,
                    tables_text=tables_text,
                    metadata=metadata,
                )
            )

    # Backfill effective_date if found on page 2 into page 1 metadata too.
    if effective_date:
        for record in records:
            record.metadata["effective_date"] = effective_date

    logger.info(
        "Loaded %s (%d pages, category=%s, effective_date=%s)",
        filename,
        len(records),
        category,
        effective_date or "unspecified",
    )
    return records


def load_all_pdfs(data_dir: str | Path) -> List[RawPageRecord]:
    """Load every PDF inside the configured data directory in sorted order."""
    directory = Path(data_dir).resolve()
    if not directory.exists():
        logger.warning("Data directory does not exist: %s", directory)
        return []

    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", directory)
        return []

    all_records: List[RawPageRecord] = []
    for pdf_path in pdf_files:
        all_records.extend(load_pdf(pdf_path))
    return all_records
