"""Section-aware and FAQ-aware chunking preserving financial context and metadata."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.preprocessing import CleanedSection, extract_policy_clause

FAQ_PAIR_SPLIT_PATTERN = re.compile(r"(?=(?:^|\n)(?:Q\d*[:.]|Question\s+\d+[:.]))", re.IGNORECASE)


@dataclass
class DocumentChunk:
    """A single indexable chunk ready for embedding and vector storage."""

    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _make_chunk_id(source: str, page: int, chunk_index: int, text: str) -> str:
    """Generate a deterministic unique chunk ID tied to source, page, and content."""
    digest = hashlib.sha1(f"{source}:{page}:{chunk_index}:{text[:200]}".encode("utf-8")).hexdigest()[:12]
    safe_source = re.sub(r"[^a-zA-Z0-9]+", "_", source).strip("_").lower()
    return f"{safe_source}_p{page}_c{chunk_index}_{digest}"


def _format_contextual_chunk(section: str, body: str, content_type: str, clause: str | None) -> str:
    """Prefix each chunk with its section heading (and clause) for stronger semantic retrieval."""
    header_parts = []
    if section and section.lower() not in body.lower()[:120]:
        header_parts.append(f"Section: {section}")
    if clause and clause.lower() not in body.lower():
        header_parts.append(f"Ref: {clause}")
    if content_type == "table":
        header_parts.append("Type: Structured Table")
    header = " | ".join(header_parts)
    return f"{header}\n{body.strip()}" if header else body.strip()


def _split_faq_block(text: str) -> List[str]:
    """Keep individual FAQ question-answer pairs together whenever possible."""
    parts = [p.strip() for p in FAQ_PAIR_SPLIT_PATTERN.split(text) if p.strip()]
    return parts if len(parts) > 1 else [text]


def _split_table_block(text: str, max_chars: int) -> List[str]:
    """Split large structured tables on row boundaries instead of mid-cell."""
    if len(text) <= max_chars:
        return [text]
    rows = [r.strip() for r in text.splitlines() if r.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for row in rows:
        addition = len(row) + 1
        if current and current_len + addition > max_chars:
            chunks.append("\n".join(current))
            # Retain the final row as lightweight continuity only if still compact.
            current = [row]
            current_len = addition
        else:
            current.append(row)
            current_len += addition
    if current:
        chunks.append("\n".join(current))
    return chunks


def _faq_dedupe_key(source: str, faq_text: str) -> str:
    """Normalize FAQ numbering and trailing '(case N)' suffixes to collapse cycled FAQ duplicates."""
    first_line = faq_text.splitlines()[0].strip() if faq_text.splitlines() else ""
    question_part = re.sub(r"^Q\d*[:.]\s*", "", first_line, flags=re.I)
    question_part = re.sub(r"\([^)]*\d+\)\s*$", "", question_part).strip().lower()
    question_part = re.sub(r"\s+", " ", question_part)
    return f"{source}|faq|{question_part}"


def chunk_sections(
    sections: List[CleanedSection],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> List[DocumentChunk]:
    """Split cleaned sections into traceable chunks while retaining metadata and headings."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        length_function=len,
    )

    chunks: List[DocumentChunk] = []
    per_doc_counter: dict[str, int] = {}
    seen_faq_keys: set[str] = set()

    for sec in sections:
        source = sec.metadata.get("source", "unknown.pdf")
        page = int(sec.metadata.get("page", 1))

        if sec.content_type == "table":
            raw_pieces = _split_table_block(sec.text, max_chars=max(chunk_size, 900))
        elif sec.content_type == "faq":
            faq_pairs = _split_faq_block(sec.text)
            raw_pieces = []
            for pair in faq_pairs:
                # Skip cycled duplicate FAQ entries inside the same PDF (keeps first canonical Q&A).
                if re.match(r"^Q\d*[:.]", pair.strip(), flags=re.I):
                    fkey = _faq_dedupe_key(source, pair)
                    if fkey in seen_faq_keys:
                        continue
                    seen_faq_keys.add(fkey)
                if len(pair) <= int(chunk_size * 1.25):
                    raw_pieces.append(pair)
                else:
                    raw_pieces.extend(splitter.split_text(pair))
        else:
            raw_pieces = splitter.split_text(sec.text)

        for piece in raw_pieces:
            cleaned_piece = piece.strip()
            if len(cleaned_piece) < 25:
                continue

            clause = extract_policy_clause(cleaned_piece) or sec.policy_clause
            contextual_text = _format_contextual_chunk(
                section=sec.section,
                body=cleaned_piece,
                content_type=sec.content_type,
                clause=clause,
            )

            idx = per_doc_counter.get(source, 0)
            per_doc_counter[source] = idx + 1

            chunk_metadata = {
                "source": source,
                "category": sec.metadata.get("category", "general"),
                "category_label": sec.metadata.get("category_label", "General Banking"),
                "page": page,
                "section": sec.section,
                "policy_clause": clause or "",
                "effective_date": sec.metadata.get("effective_date", ""),
                "doc_hash": sec.metadata.get("doc_hash", ""),
                "content_type": sec.content_type,
                "chunk_index": idx,
            }

            chunk_id = _make_chunk_id(source, page, idx, contextual_text)
            chunks.append(DocumentChunk(chunk_id=chunk_id, text=contextual_text, metadata=chunk_metadata))

    return chunks
