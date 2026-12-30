"""Evidence-only answer generation with optional OpenAI and a multilingual local mode."""

from __future__ import annotations

import os
from typing import Any


LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}


def _localized_evidence(hit: dict[str, Any], language: str) -> str:
    if hit.get("answer_language") == language and hit.get("answer_text"):
        return str(hit["answer_text"])
    if language == "en":
        return hit.get("original_text", "")
    localized = hit.get("localized_text", {}) or {}
    return localized.get(language) or hit.get("original_text", "")


def generate_answer(
    question: str,
    language: str,
    evidence_chunks: list[dict[str, Any]],
    use_llm: bool = True,
) -> dict[str, Any]:
    selected = evidence_chunks[:3]
    if not selected:
        return {"answer": "", "mode": "none", "language": language}

    api_key = os.getenv("OPENAI_API_KEY")
    if use_llm and api_key:
        try:
            from openai import OpenAI

            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            evidence_parts = []
            for chunk in selected:
                content = _localized_evidence(chunk, language)
                if chunk.get("source_url"):
                    location = f"{chunk.get('section_heading', '')} | {chunk['source_url']}"
                else:
                    location = f"page {chunk.get('page_number')} | {chunk.get('section_heading', '')}"
                evidence_parts.append(f"[{chunk['document_id']} | {location}] {content}")
            evidence = "\n\n".join(evidence_parts)
            citation_instruction = (
                "Cite factual paragraphs with [scheme_id, section]; source URLs are listed separately."
                if any(chunk.get("source_url") for chunk in selected)
                else "Cite factual paragraphs with [document_id, section]."
            )
            prompt = (
                f"Answer the question in {LANGUAGE_NAMES.get(language, 'English')}. Use only the supplied evidence. "
                "If the evidence does not answer the question, say that it is not stated. Do not infer a missing amount, "
                f"deadline, or rule. {citation_instruction}\n\n"
                f"Question: {question}\n\nEvidence:\n{evidence}"
            )
            response = OpenAI(api_key=api_key).chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": "You are a careful multilingual research assistant."},
                    {"role": "user", "content": prompt},
                ],
            )
            answer = response.choices[0].message.content or ""
            if answer.strip():
                return {"answer": answer.strip(), "mode": f"OpenAI ({model})", "language": language, "used_chunk_ids": [c["chunk_id"] for c in selected]}
        except Exception:
            # Provider errors may contain request diagnostics; do not echo them to CLI/UI.
            llm_error = "OpenAI answer generation failed; using the local extractive mode."
    else:
        llm_error = None

    snippets = []
    used_chunk_ids = []
    seen = set()
    for hit in selected:
        content = _localized_evidence(hit, language).strip()
        if not content or content in seen:
            continue
        seen.add(content)
        citation = f"[{hit.get('scheme_id', hit['document_id'])}, {hit.get('section_heading', 'source')}]"
        snippets.append(f"{content} {citation}")
        used_chunk_ids.append(hit["chunk_id"])
        if len(snippets) >= 3:
            break
    labels = {
        "en": "The source evidence states:",
        "hi": "स्रोत के साक्ष्य के अनुसार:",
        "mr": "स्रोत पुराव्यानुसार:",
    }
    result = f"{labels.get(language, labels['en'])}\n\n" + "\n\n".join(snippets)
    output = {"answer": result, "mode": "extractive multilingual fallback", "language": language, "used_chunk_ids": used_chunk_ids}
    if llm_error:
        output["llm_error"] = llm_error
    return output
