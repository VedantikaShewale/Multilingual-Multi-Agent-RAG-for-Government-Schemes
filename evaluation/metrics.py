"""Metrics for retrieval and citations with optional source page numbers."""

from __future__ import annotations

from typing import Any

SourceKey = tuple[str, str, int | None]


def _page_number(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _source_key(document_id: Any, section: Any, page: Any) -> SourceKey:
    return (str(document_id or ""), str(section or "").strip().casefold(), _page_number(page))


def reference_keys(question: dict[str, Any]) -> set[SourceKey]:
    return {
        _source_key(source.get("document_id"), source.get("section"), source.get("page"))
        for source in question.get("relevant_sources", [])
    }


def recall_at_k(ranked: list[dict[str, Any]], question: dict[str, Any], k: int = 5) -> float:
    expected = reference_keys(question)
    if not expected:
        return 1.0 if not question["answerable"] else 0.0
    found = {
        _source_key(item.get("document_id"), item.get("section_heading"), item.get("page_number"))
        for item in ranked[:k]
    }
    return len(found & expected) / len(expected)


def reciprocal_rank(ranked: list[dict[str, Any]], question: dict[str, Any]) -> float:
    expected = reference_keys(question)
    for rank, item in enumerate(ranked, start=1):
        key = _source_key(item.get("document_id"), item.get("section_heading"), item.get("page_number"))
        if key in expected:
            return 1.0 / rank
    return 0.0


def citation_scores(result: dict[str, Any], question: dict[str, Any]) -> dict[str, float]:
    expected = reference_keys(question)
    actual = {
        _source_key(citation.get("document_id"), citation.get("section"), citation.get("page"))
        for citation in result.get("citations", [])
    }
    if not expected:
        empty_score = 1.0 if not actual else 0.0
        return {"citation_precision": empty_score, "citation_recall": empty_score}
    return {
        "citation_precision": len(actual & expected) / max(1, len(actual)),
        "citation_recall": len(actual & expected) / len(expected),
    }


def binary_summary(values: list[bool]) -> float:
    return sum(values) / max(1, len(values))
