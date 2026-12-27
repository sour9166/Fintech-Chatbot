"""Text cleaning and normalization tailored for financial PDF knowledge bases."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from app.services.document_loader import RawPageRecord

# Patterns for standalone page numbers & common boilerplate footers.
PAGE_NUMBER_PATTERN = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|\-\s*\d+\s*\-)\s*$",
    re.IGNORECASE,
)

# Section heading detection (e.g. "Section 4: Interest Rate Mechanics", "4.1 Processing Fees").
SECTION_HEADING_PATTERN = re.compile(
    r"^(?:"
    r"(?i:section|chapter|part|annexure|appendix|schedule)\s+[A-Z0-9]+(?:\.[0-9]+)*(?:-[A-Z0-9]+)*\s*[:\-\u2013\u2014]\s*.+"
    r"|\d+\.\d+(?:\.\d+)?\s+[A-Z][A-Za-z0-9 &/\-\(\),\.]{2,90}"
    r"|[A-Z][A-Z &/\(\)]{5,55}"
    r")$"
)

# Policy reference code detector (e.g. "FB-PL-2026-04", "POL-12.3", "Clause 4.2", "FAQ-08").
POLICY_CLAUSE_PATTERN = re.compile(
    r"\b(?:FB[\-_][A-Z]{2,5}[\-_][0-9A-Z\-_.]+|POL[\-_][0-9A-Z\-_.]+|"
    r"REF[\-_][0-9A-Z\-_.]+|Clause\s+\d+(?:\.\d+)*|FAQ[\s\-_#]*\d+)\b",
    re.IGNORECASE,
)

# Fix common mojibake / broken Unicode currency artifacts without stripping symbols.
CURRENCY_FIXES: Tuple[Tuple[str, str], ...] = (
    ("\u00a0", " "),
    ("\u200b", ""),
    ("\ufeff", ""),
    ("â‚¹", "₹"),
    ("Rs. ", "₹"),
    ("INR ", "₹"),
    ("\u2013", "-"),
    ("\u2014", " - "),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("ﬁ", "fi"),
    ("ﬂ", "fl"),
)

# Markdown TOC link lines (e.g. "• [Section 1: Policy Clause 1](#section-1)")
TOC_LINK_PATTERN = re.compile(r"^\s*[•\-*]?\s*\[[^\]]+\]\(#[^)]+\)\s*$")


@dataclass
class CleanedSection:
    """A cleaned, section-tagged block of financial policy text."""

    text: str
    section: str
    policy_clause: Optional[str] = None
    content_type: str = "prose"  # prose, table, faq
    metadata: dict = field(default_factory=dict)


def normalize_currency_and_symbols(text: str) -> str:
    """Normalize broken Unicode glyphs while preserving all financial values and symbols."""
    for bad, good in CURRENCY_FIXES:
        text = text.replace(bad, good)
    # In the supplied FinBase PDFs, the rupee symbol (₹) extracts as BLACK SQUARE (■)
    # in visual renderers and as capital ASCII 'I' before digits in PyMuPDF text extraction.
    text = re.sub(r"\u25a0\s*(?=\d)", "₹", text)
    text = re.sub(r"(?<![A-Za-z0-9\-])I(?=\d+(?:,\d+)*(?:\.\d+)?[LlKk]?\b)", "₹", text)
    # Strip literal Markdown bold markers (**text**) and inline backticks (`email`) without dropping content.
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = text.replace("`", "")
    # Rejoin hyphenated line breaks inside words: "fore-\nclosure" -> "foreclosure"
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Normalize ₹ spacing: "₹ 1,000" -> "₹1,000"
    text = re.sub(r"₹\s+(\d)", r"₹\1", text)
    return text


def detect_repeated_lines(pages: List[RawPageRecord], min_ratio: float = 0.5) -> set[str]:
    """Identify repeated page headers/footers that appear on most pages of the same document."""
    if len(pages) < 3:
        return set()

    counter: Counter[str] = Counter()
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        if not lines:
            continue
        # Only inspect top 2 and bottom 2 lines of each page as header/footer candidates.
        edge_lines = set(lines[:2] + lines[-2:])
        for line in edge_lines:
            if len(line) <= 120:
                counter[line] += 1

    threshold = max(3, int(len(pages) * min_ratio))
    return {line for line, count in counter.items() if count >= threshold}


def is_section_heading(line: str) -> bool:
    """Heuristically decide whether a line is a section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) < 4 or len(stripped) > 105:
        return False
    # Exclude lines that look like sentences, inline policy citations, or table codes.
    if stripped.endswith((".", "?", "!")) or "[Reference" in stripped or stripped.startswith("•"):
        return False
    if "₹" in stripped or "%" in stripped:
        return False
    # Reject single-token uppercase codes like MET-PL-701, PL-MICRO, PAY-ERR-401.
    if " " not in stripped and "-" in stripped:
        return False
    # Avoid treating pure FAQ question labels or bullet items as section headers.
    if stripped.startswith(("-", "*", "•", "Q:", "A:", "Q.", "A.")):
        return False
    return bool(SECTION_HEADING_PATTERN.match(stripped))


def extract_policy_clause(text: str) -> Optional[str]:
    """Extract the first explicit policy clause or FAQ identifier found in text."""
    match = POLICY_CLAUSE_PATTERN.search(text)
    if match:
        return match.group(0).strip()
    return None


def _join_broken_lines(lines: List[str]) -> str:
    """Rejoin wrapped lines within paragraphs while preserving headings, bullets, and table rows."""
    if not lines:
        return ""

    output_blocks: List[str] = []
    buffer: List[str] = []

    def flush() -> None:
        if buffer:
            joined = " ".join(buffer)
            joined = re.sub(r"[ \t]{2,}", " ", joined).strip()
            if joined:
                output_blocks.append(joined)
            buffer.clear()

    for raw_line in lines:
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            flush()
            continue

        is_bullet = bool(re.match(r"^(?:[-*•]|\d+[.)]|Q\d*[:.]|A\d*[:.])\s+", line))
        is_pipe_row = "|" in line
        if is_section_heading(line) or is_bullet or is_pipe_row:
            flush()
            output_blocks.append(line)
            continue

        if buffer:
            prev = buffer[-1]
            # Start a new paragraph if previous line clearly ended a sentence and length looks complete.
            if prev.endswith((".", "!", "?", ":")) and len(prev) < 60:
                flush()
        buffer.append(line)

    flush()
    return "\n\n".join(output_blocks)


def clean_page_text(text: str, repeated_lines: Optional[set[str]] = None) -> str:
    """Clean extracted PDF prose while preserving headings, clauses, and financial numbers."""
    repeated_lines = repeated_lines or set()
    normalized = normalize_currency_and_symbols(text)
    kept_lines: List[str] = []

    for line in normalized.splitlines():
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if stripped in repeated_lines:
            continue
        if PAGE_NUMBER_PATTERN.match(stripped):
            continue
        # Remove pure Markdown table-of-contents link noise and standalone "Table of Contents" label.
        if TOC_LINK_PATTERN.match(stripped) or stripped.lower() == "table of contents":
            continue
        kept_lines.append(stripped)

    return _join_broken_lines(kept_lines)


def _split_into_sections(
    cleaned_text: str,
    initial_section: str,
) -> List[Tuple[str, str]]:
    """Split cleaned page text into (section_heading, body_text) pairs."""
    if not cleaned_text.strip():
        return []

    blocks = [b.strip() for b in cleaned_text.split("\n\n") if b.strip()]
    sections: List[Tuple[str, List[str]]] = []
    current_heading = initial_section
    current_body: List[str] = []

    for block in blocks:
        if is_section_heading(block):
            if current_body:
                sections.append((current_heading, current_body))
                current_body = []
            current_heading = block
        else:
            current_body.append(block)

    if current_body:
        sections.append((current_heading, current_body))
    elif not sections:
        sections.append((current_heading, [cleaned_text.strip()]))

    return [(heading, "\n\n".join(body)) for heading, body in sections if body]


def _template_fingerprint(text: str) -> str:
    """Build a digit-and-code-normalized fingerprint to collapse repeated boilerplate templates.

    Used ONLY inside the same source PDF so genuinely different policies or distinct
    financial values in non-boilerplate sections are never accidentally merged.
    """
    lowered = text.lower()
    # Strip bracketed reference tags and trailing "(Operational case N)" markers for comparison.
    lowered = re.sub(r"\[reference[^\]]*\]", "", lowered)
    lowered = re.sub(r"\([^)]*\b\d+\)", "", lowered)
    # Collapse generated reference codes (e.g., FB-WLTH-007, PAY-ERR-501, WLTH-SEBI-0082).
    lowered = re.sub(r"\b[a-z]{2,6}(?:-[a-z0-9]{2,6}){1,3}\b", "<code>", lowered)
    # Collapse pure numbering tokens like "7.1", "006", "18".
    lowered = re.sub(r"\b\d+(?:\.\d+)*\b", "<n>", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def preprocess_pages(pages: List[RawPageRecord]) -> List[CleanedSection]:
    """Clean pages per document, extract headings/clauses, and collapse repeated boilerplate safely.

    We preserve the first canonical instance of every repeated operational template section
    (e.g., Sections 6..20 sharing identical text with incremented IDs) so core policy sections,
    Master Schedules (Section 21), Exclusions (Section 22), and unique FAQs dominate retrieval.
    """
    if not pages:
        return []

    # Group pages by source PDF to detect document-specific repeated headers/footers.
    by_source: dict[str, List[RawPageRecord]] = {}
    for page in pages:
        src = page.metadata.get("source", "unknown.pdf")
        by_source.setdefault(src, []).append(page)

    cleaned_sections: List[CleanedSection] = []
    seen_exact: set[str] = set()
    seen_template_fingerprints: set[str] = set()

    for source, doc_pages in by_source.items():
        doc_pages.sort(key=lambda p: p.metadata.get("page", 0))
        repeated_lines = detect_repeated_lines(doc_pages)
        current_section = "General Policy"

        for page in doc_pages:
            cleaned_prose = clean_page_text(page.text, repeated_lines=repeated_lines)
            page_sections = _split_into_sections(cleaned_prose, initial_section=current_section)

            for heading, body in page_sections:
                current_section = heading
                clause = extract_policy_clause(f"{heading}\n{body}")
                normalized_body = re.sub(r"\s+", " ", body.lower())
                dedupe_key = hashlib.sha256(
                    f"{source}|{heading}|{clause or ''}|{normalized_body}".encode("utf-8")
                ).hexdigest()
                if dedupe_key in seen_exact:
                    continue
                seen_exact.add(dedupe_key)

                # Collapse repeated numbered template sections (e.g., "Standards 6" .. "Standards 20")
                # while keeping the canonical first occurrence and never touching distinct policy text.
                is_numbered_template = bool(
                    re.search(r"\bstandards?\s+\d+$|\bprotocol\s+\d+$", heading.strip(), re.I)
                )
                is_faq = "faq" in heading.lower() or bool(re.search(r"(^|\n)Q\d*[:.]", body))
                if is_numbered_template and len(body) >= 200 and not is_faq:
                    heading_skeleton = re.sub(r"\d+", "<n>", heading.lower()).strip()
                    tpl_key = hashlib.sha256(
                        f"{source}|tpl|{heading_skeleton}|{_template_fingerprint(body)}".encode("utf-8")
                    ).hexdigest()
                    if tpl_key in seen_template_fingerprints:
                        continue
                    seen_template_fingerprints.add(tpl_key)

                content_type = "faq" if is_faq else "prose"
                metadata = dict(page.metadata)
                metadata["section"] = heading
                if clause:
                    metadata["policy_clause"] = clause
                cleaned_sections.append(
                    CleanedSection(
                        text=body,
                        section=heading,
                        policy_clause=clause,
                        content_type=content_type,
                        metadata=metadata,
                    )
                )

            # Attach structured tables extracted from the same page with active section context.
            for table_text in page.tables_text:
                normalized_table = normalize_currency_and_symbols(table_text).strip()
                if not normalized_table:
                    continue
                clause = extract_policy_clause(normalized_table)
                table_key = hashlib.sha256(
                    f"{source}|table|{current_section}|{normalized_table}".encode("utf-8")
                ).hexdigest()
                if table_key in seen_exact:
                    continue
                seen_exact.add(table_key)

                # Also skip duplicate tables inside repeated template sections.
                if re.search(r"\bstandards?\s+\d+$|\bprotocol\s+\d+$", current_section.strip(), re.I):
                    tpl_table_key = hashlib.sha256(
                        f"{source}|tbl_tpl|{_template_fingerprint(normalized_table)}".encode("utf-8")
                    ).hexdigest()
                    if tpl_table_key in seen_template_fingerprints:
                        continue
                    seen_template_fingerprints.add(tpl_table_key)

                metadata = dict(page.metadata)
                metadata["section"] = current_section
                if clause:
                    metadata["policy_clause"] = clause
                cleaned_sections.append(
                    CleanedSection(
                        text=normalized_table,
                        section=current_section,
                        policy_clause=clause,
                        content_type="table",
                        metadata=metadata,
                    )
                )

    return cleaned_sections
