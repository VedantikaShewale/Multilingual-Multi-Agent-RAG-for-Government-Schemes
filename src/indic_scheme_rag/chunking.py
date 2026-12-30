"""Section-aware chunking that retains PDF page and document provenance."""

from __future__ import annotations

import re
from typing import Any


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(sentence):
                end = min(start + max_chars, len(sentence))
                chunks.append(sentence[start:end])
                if end == len(sentence):
                    break
                start = max(end - overlap, start + 1)
            continue
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail} {sentence}".strip()
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def structure_aware_chunks(
    extracted_sections: list[dict[str, Any]],
    documents: dict[str, dict[str, Any]],
    max_chars: int = 900,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for source in extracted_sections:
        doc = documents[source["document_id"]]
        localized = doc.get("sections", {}).get(source["section_heading"], {})
        pieces = _split_text(source["original_text"], max_chars, overlap)
        for part_no, piece in enumerate(pieces, start=1):
            translations = [localized.get("hi", ""), localized.get("mr", "")]
            # Put document-level identity in every indexed chunk so an exact scheme mention
            # continues to discriminate eligibility/benefit sections from similar guidelines.
            index_header = " ".join((
                str(source.get("document_title") or ""),
                str(doc.get("scheme_name") or doc.get("title") or ""),
                str(doc.get("category") or ""),
            )).strip()
            search_text = "\n".join([index_header, piece, *[t for t in translations if t]])
            chunk_id = f"{source['document_id']}-P{source['page_number']:02d}-C{part_no:02d}"
            chunks.append({
                "chunk_id": chunk_id,
                "document_id": source["document_id"],
                "document_title": source["document_title"],
                "section_heading": source["section_heading"],
                "page_number": source["page_number"],
                "chunk_number_in_section": part_no,
                "original_text": piece,
                "localized_text": localized,
                "search_text": search_text,
            })
    return chunks
