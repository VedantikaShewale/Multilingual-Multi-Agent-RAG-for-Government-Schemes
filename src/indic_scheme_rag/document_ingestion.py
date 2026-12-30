"""Extract text, page numbers, and recognizable section headings from PDFs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_SECTION_HEADINGS = {
    "overview", "scheme overview", "objectives", "eligibility", "eligibility criteria",
    "benefits", "application procedure", "application process", "required documents",
    "documents required", "exclusions and limitations", "important conditions",
    "frequently asked questions", "उद्देश्य", "पात्रता", "पात्रता मानदंड", "लाभ",
    "आवेदन प्रक्रिया", "आवश्यक दस्तावेज", "महत्वपूर्ण शर्तें", "अक्सर पूछे जाने वाले प्रश्न",
    "उद्दिष्टे", "पात्रता निकष", "फायदे", "अर्ज प्रक्रिया", "आवश्यक कागदपत्रे",
    "महत्त्वाच्या अटी", "वारंवार विचारले जाणारे प्रश्न",
}


def _find_section_heading(page_text: str) -> str | None:
    for line in page_text.splitlines()[:15]:
        candidate = line.strip()
        if not candidate or len(candidate) > 120:
            continue
        explicit = re.match(r"^(?:section|भाग|विभाग)\s*:\s*(.+)$", candidate, flags=re.IGNORECASE)
        if explicit:
            return explicit.group(1).strip()
        numbered = re.match(r"^\d+(?:\.\d+)*(?:[.)])?\s+(.{2,100})$", candidate)
        if numbered:
            return numbered.group(1).strip()
        if candidate.casefold().rstrip(":") in _SECTION_HEADINGS:
            return candidate.rstrip(":")
        if candidate.isupper() and len(candidate.split()) <= 12:
            return candidate
    return None


def extract_pdf_pages(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Extract selectable text from a PDF. Scanned pages require a separate OCR step."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for PDF ingestion; install the core requirements.") from exc

    try:
        with fitz.open(path) as pdf:
            pages = []
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if not text:
                    continue
                pages.append({
                    "page_number": page_number,
                    "text": text,
                    "section_heading": _find_section_heading(text),
                })
    except Exception as exc:
        raise RuntimeError(f"Could not extract selectable text from {path.name} with PyMuPDF.") from exc
    return pages, "PyMuPDF"


def ingest_pdf(path: Path, document: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Return page-level records compatible with the structure-aware chunker."""
    document_id = str(document.get("document_id") or document.get("scheme_id") or "").strip()
    if not document_id:
        raise ValueError("PDF metadata must provide document_id or scheme_id.")
    title = str(document.get("document_title") or document.get("title") or document_id).strip()
    pages, engine = extract_pdf_pages(path)
    records = [
        {
            "document_id": document_id,
            "document_title": title,
            "section_heading": page["section_heading"] or f"Page {page['page_number']}",
            "page_number": page["page_number"],
            "original_text": page["text"],
        }
        for page in pages
    ]
    return records, engine
