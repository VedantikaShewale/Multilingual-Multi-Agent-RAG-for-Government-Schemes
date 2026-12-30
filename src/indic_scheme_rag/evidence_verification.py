"""Relevance, evidence sufficiency, provenance, and answer-support checks."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from indic_scheme_rag.query_understanding import important_terms


def _norm(text: str) -> str:
    return text.lower().translate(str.maketrans("०१२३४५६७८९", "0123456789"))


def _valid_source_reference(hit: dict[str, Any], page_manifest: dict[str, set[int]]) -> bool:
    page = hit.get("page_number")
    if page is not None:
        document_id = hit.get("document_id")
        try:
            return document_id in page_manifest and int(page) in page_manifest.get(document_id, set())
        except (TypeError, ValueError):
            return False
    url = str(hit.get("source_url") or "")
    scheme_id = str(hit.get("scheme_id") or "")
    if not url or not scheme_id:
        return False
    parsed = urlparse(url)
    path_parts = [part for part in parsed.path.rstrip("/").split("/") if part]
    return parsed.scheme == "https" and parsed.netloc == "www.myscheme.gov.in" and len(path_parts) >= 2 and path_parts[-1] == scheme_id


def verify_evidence(
    plan: dict[str, Any],
    hits: list[dict[str, Any]],
    page_manifest: dict[str, set[int]],
) -> dict[str, Any]:
    question_terms = important_terms(plan.get("support_query", plan["original_query"]))
    if not question_terms or not hits:
        return {
            "relevant": False,
            "sufficient": False,
            "source_refs_valid": not hits,
            "coverage": 0.0,
            "matched_terms": [],
            "reason": "No retrievable evidence was found.",
        }
    title_entities = [
        entity for entity in plan.get("entities", [])
        if any(entity.lower() in hit.get("document_title", "").lower() for hit in hits[:5])
    ]
    target_doc_ids = {
        hit["document_id"] for hit in hits[:5]
        if any(entity.lower() in hit.get("document_title", "").lower() for entity in title_entities)
    }
    evidence_hits = [hit for hit in hits[:5] if not target_doc_ids or hit["document_id"] in target_doc_ids]
    evidence = "\n".join(hit.get("search_text", hit.get("original_text", "")) for hit in evidence_hits)
    evidence_norm = _norm(evidence)
    matched = [term for term in question_terms if term in evidence_norm]
    coverage = len(set(matched)) / max(1, len(set(question_terms)))
    source_ok = all(_valid_source_reference(hit, page_manifest) for hit in hits)
    section_map = {
        "eligibility": {"eligibility criteria", "frequently asked questions"},
        "benefit": {"benefits", "frequently asked questions"},
        "application": {"application procedure", "required documents", "important conditions", "frequently asked questions"},
        "exclusions": {"exclusions and limitations", "frequently asked questions"},
    }
    query_text = plan.get("support_query", plan["original_query"]).lower()
    asks_specific_amount = any(term in query_text for term in ("how much", "amount", "maximum", "cap", "कितना", "कितनी", "राशि", "किती", "रक्कम", "कमाल", "अधिकतम"))
    missing_sections = []
    for intent in plan.get("intents", [plan.get("intent", "general")]):
        allowed = section_map.get(intent)
        def section_supports(hit: dict[str, Any]) -> bool:
            section = str(hit.get("section_canonical") or hit.get("section_heading", "")).lower()
            if section not in (allowed or set()):
                return False
            if section == "frequently asked questions" and intent == "benefit" and asks_specific_amount:
                return bool(re.search(r"\d", hit.get("search_text", "")))
            return True
        if allowed and not any(section_supports(hit) for hit in evidence_hits):
            missing_sections.append(intent)
    has_two_terms = len(set(matched)) >= 2
    missing_topic = {"website", "url", "portal", "appeal", "committee"} & set(question_terms)
    missing_topic_terms = {term for term in missing_topic if term not in evidence_norm}
    relevant = has_two_terms and coverage >= 0.12 and not missing_topic_terms
    sufficient = relevant and coverage >= 0.30 and source_ok and not missing_topic_terms and not missing_sections
    reason = "Evidence overlaps the query and has valid source references." if sufficient else (
        "Retrieved evidence does not cover enough of the query's distinguishing terms." if not relevant or coverage < 0.30
        else ("A distinguishing requested topic is not present in the evidence." if missing_topic_terms
              else ("A requested answer section is missing from the retrieved evidence." if missing_sections
                    else "Retrieved source/page metadata could not be validated."))
    )
    return {
        "relevant": relevant,
        "sufficient": sufficient,
        "source_refs_valid": source_ok,
        "coverage": round(coverage, 3),
        "matched_terms": sorted(set(matched)),
        "missing_distinguishing_topics": sorted(missing_topic_terms),
        "missing_intent_sections": missing_sections,
        "reason": reason,
    }


def verify_answer_support(answer: str, evidence_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """A conservative lexical support check; not a semantic truth or confidence score."""
    evidence = _norm(" ".join(c.get("search_text", c.get("original_text", "")) for c in evidence_chunks))
    answer_without_citations = re.sub(r"\[[^\]]*\]", " ", answer)
    normalized_answer = _norm(answer_without_citations)
    amounts = re.findall(r"(?<![a-z])(?:inr\s*)?(\d[\d,]*(?:\.\d+)?)\s*(?:%|percent|years?|months?|days?|hectares?)?", normalized_answer)
    unsupported_amounts = [amount.strip() for amount in amounts if amount.strip() and amount.strip() not in evidence]
    # The UI appends structured citations separately. For fallback responses the factual sentence
    # is an exact extracted or parallel section text, which must occur in evidence.
    factual_words = important_terms(normalized_answer)
    evidence_words = set(important_terms(evidence))
    overlap = len(set(factual_words) & evidence_words) / max(1, len(set(factual_words)))
    supported = not unsupported_amounts and overlap >= 0.45
    return {
        "supported": supported,
        "unsupported_numeric_claims": unsupported_amounts,
        "lexical_overlap_proxy": round(overlap, 3),
        "note": "Lexical and numeric support proxy only; it does not prove semantic entailment.",
    }
