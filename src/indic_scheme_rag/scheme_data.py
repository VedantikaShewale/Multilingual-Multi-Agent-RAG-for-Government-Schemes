"""Adapters and integrity checks for the teammate's multilingual JSONL schema."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LANGUAGES = ("en", "hi", "mr")
SECTION_CANONICAL = {
    "overview": "scheme overview",
    "benefits": "benefits",
    "eligibility": "eligibility criteria",
    "documents": "required documents",
    "application_offline": "application procedure",
    "application_online": "application procedure",
    "application_online_via_csc": "application procedure",
}


def reference_chunk_dir(path: str | Path | None = None) -> Path:
    configured = path or os.getenv("MVP_SCHEME_DATA_DIR")
    resolved = Path(configured) if configured else PROJECT_ROOT / "external" / "MultiLingual-Rag" / "chunks"
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Scheme JSONL directory not found: {resolved}. Set MVP_SCHEME_DATA_DIR to the external corpus chunks directory."
        )
    return resolved


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path.name}:{line_number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path.name}:{line_number}")
            rows.append(row)
    return rows


def adapt_chunk_record(row: dict[str, Any]) -> dict[str, Any]:
    """Map the reference fields to the existing RAG evidence contract, preserving source fields."""
    required = ("chunk_id", "parent_id", "scheme_id", "language", "section", "scheme_name", "source_url")
    missing = [key for key in required if not row.get(key)]
    if missing:
        raise ValueError(f"Reference chunk is missing required fields: {', '.join(missing)}")
    language = str(row["language"])
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported reference chunk language: {language}")
    body = str(row.get("body") or "").strip()
    text = str(row.get("text") or "").strip()
    if not body:
        raise ValueError(f"Reference chunk {row['chunk_id']} has an empty body")
    section_slug = str(row["section"])
    section_label = str(row.get("section_label") or section_slug)
    title = str(row["scheme_name"])
    header = f"Scheme: {title} | State: {row.get('state') or ''} | Section: {section_label}"
    adapted = dict(row)
    adapted.update({
        "document_id": str(row["scheme_id"]),
        "document_title": title,
        "section_heading": section_label,
        "section_canonical": SECTION_CANONICAL.get(section_slug, section_label.lower()),
        "page_number": None,
        "original_text": body,
        "localized_text": {language: body},
        "search_text": text or f"{header}\n{body}",
        "record_source": "reference_jsonl",
    })
    return adapted


def load_multilingual_chunks(path: str | Path | None = None) -> dict[str, list[dict[str, Any]]]:
    directory = reference_chunk_dir(path)
    result: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    for language in LANGUAGES:
        filename = directory / f"chunks_{language}.jsonl"
        if not filename.is_file():
            raise FileNotFoundError(f"Missing {language} scheme chunks: {filename}")
        rows = [adapt_chunk_record(row) for row in read_jsonl(filename)]
        for row in rows:
            if row["language"] != language:
                raise ValueError(f"Language mismatch in {filename.name} for {row['chunk_id']}")
            if row["chunk_id"] in seen_ids:
                raise ValueError(f"Duplicate chunk ID across language files: {row['chunk_id']}")
            seen_ids.add(row["chunk_id"])
        result[language] = rows
    return result


def validate_reference_files(path: str | Path | None = None) -> dict[str, Any]:
    """Read-only local integrity check; does not create or update any index or database."""
    directory = reference_chunk_dir(path)
    languages: dict[str, Any] = {}
    scheme_sets: dict[str, set[str]] = {}
    global_chunk_ids: set[str] = set()
    cross_language_duplicate_chunk_ids = 0
    for language in LANGUAGES:
        chunks_path = directory / f"chunks_{language}.jsonl"
        parents_path = directory / f"parents_{language}.jsonl"
        chunks = read_jsonl(chunks_path)
        parents = read_jsonl(parents_path)
        chunk_ids = [str(row.get("chunk_id") or "") for row in chunks]
        cross_language_duplicate_chunk_ids += sum(chunk_id in global_chunk_ids for chunk_id in set(chunk_ids))
        global_chunk_ids.update(chunk_ids)
        parent_id_list = [str(row.get("parent_id") or "") for row in parents]
        parent_ids = set(parent_id_list)
        refs = {str(row.get("parent_id") or "") for row in chunks}
        scheme_ids = {str(row.get("scheme_id") or "") for row in chunks}
        scheme_sets[language] = scheme_ids
        parents_by_id = {str(row.get("parent_id") or ""): row for row in parents}
        parent_mismatches = sum(
            1 for row in chunks
            if (parent := parents_by_id.get(str(row.get("parent_id") or ""))) is not None
            and any(row.get(field) != parent.get(field) for field in ("scheme_id", "language", "section"))
        )
        invalid_urls = 0
        for row in chunks:
            url = urlparse(str(row.get("source_url") or ""))
            path_parts = [part for part in url.path.rstrip("/").split("/") if part]
            if url.scheme != "https" or url.netloc != "www.myscheme.gov.in" or not path_parts or path_parts[-1] != str(row.get("scheme_id") or ""):
                invalid_urls += 1
        languages[language] = {
            "chunks": len(chunks),
            "parents": len(parents),
            "unique_chunk_ids": len(set(chunk_ids)),
            "unique_parent_ids": len(parent_ids),
            "duplicate_chunk_ids": len(chunk_ids) - len(set(chunk_ids)),
            "duplicate_parent_ids": len(parent_id_list) - len(parent_ids),
            "schemes": len(scheme_ids),
            "dangling_parent_references": len(refs - parent_ids),
            "parent_metadata_mismatches": parent_mismatches,
            "missing_source_urls": sum(not row.get("source_url") for row in chunks),
            "invalid_source_url_shapes": invalid_urls,
            "empty_bodies": sum(not str(row.get("body") or "").strip() for row in chunks),
            "language_mismatches": sum(row.get("language") != language for row in chunks),
        }
    all_schemes = set.union(*scheme_sets.values()) if scheme_sets else set()
    common_schemes = set.intersection(*scheme_sets.values()) if scheme_sets else set()
    return {
        "directory": str(directory),
        "languages": languages,
        "translation_coverage": {
            "schemes_present_in_all_languages": len(common_schemes),
            "schemes_present_in_any_language": len(all_schemes),
            "schemes_missing_each_language": {
                language: len(all_schemes - scheme_sets[language]) for language in LANGUAGES
            },
        },
        "cross_language_duplicate_chunk_ids": cross_language_duplicate_chunk_ids,
    }
