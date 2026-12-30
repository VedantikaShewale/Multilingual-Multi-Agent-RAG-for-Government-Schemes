"""Read-only multilingual query planning, retrieval, verification, and answering."""

from __future__ import annotations

import os
from typing import Any

from indic_scheme_rag.answer_generation import generate_answer
from indic_scheme_rag.evidence_verification import verify_answer_support, verify_evidence
from indic_scheme_rag.query_understanding import important_terms, plan_query, repair_query
from indic_scheme_rag.rank_fusion import reciprocal_rank_fusion
from indic_scheme_rag.real_hybrid_retrieval import RealHybridRetriever


class RAGEngine:
    """Real-corpus RAG engine. Database/vector access is read-only."""

    def __init__(self, data_backend: str | None = None):
        configured_backend = (data_backend or os.getenv("MVP_DATA_BACKEND", "neon_qdrant")).strip().lower()
        if configured_backend not in {"cloud", "real", "neon_qdrant"}:
            raise ValueError("This application uses the read-only neon_qdrant backend.")
        self.data_backend = "neon_qdrant"
        self.retriever = RealHybridRetriever()
        self.embedding_engine = self.retriever.dense_retriever.embedding_engine
        self.page_manifest: dict[str, set[int]] = {}

    @staticmethod
    def _answer_relevance(hit: dict[str, Any], plan: dict[str, Any]) -> int:
        terms = important_terms(plan.get("support_query", plan["expanded_query"]))
        terms.extend(plan.get("intents", []))
        content = hit.get("search_text", hit.get("original_text", "")).lower()
        return sum(1 for term in terms if term in content)

    @staticmethod
    def _citations_for(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        citations = []
        for hit in hits:
            citation = {
                "document_id": hit["document_id"],
                "document_title": hit["document_title"],
                "section": hit.get("section_label") or hit["section_heading"],
                "page": None,
                "chunk_id": hit["chunk_id"],
                "source_url": hit.get("source_url"),
                "language": hit.get("answer_language", hit.get("language")),
                "scheme_id": hit.get("scheme_id"),
                "parent_id": hit.get("parent_id"),
            }
            if citation not in citations:
                citations.append(citation)
        return citations

    def _answer_sources(self, hits: list[dict[str, Any]], plan: dict[str, Any]) -> list[dict[str, Any]]:
        section_map = {
            "eligibility": ["eligibility criteria", "frequently asked questions"],
            "benefit": ["benefits", "frequently asked questions"],
            "application": ["application procedure", "important conditions", "required documents", "documents", "frequently asked questions"],
            "exclusions": ["exclusions and limitations", "frequently asked questions"],
        }
        selected = []
        used = set()
        for intent in plan.get("intents", ["general"]):
            allowed = section_map.get(intent)
            if not allowed:
                continue
            candidates = [
                hit for hit in hits[:5]
                if str(hit.get("section_canonical") or hit["section_heading"]).lower() in allowed
                and hit["chunk_id"] not in used
                and hit.get("answer_language") == plan["language"]
            ]
            if not candidates:
                continue
            candidates.sort(key=lambda hit: (
                allowed.index(str(hit.get("section_canonical") or hit["section_heading"]).lower()),
                -self._answer_relevance(hit, plan),
                -hit.get("rrf_score", 0.0),
            ))
            selected.append(candidates[0])
            used.add(candidates[0]["chunk_id"])
        if not selected:
            eligible = [
                hit for hit in hits[:5]
                if hit.get("answer_language") == plan["language"]
            ]
            selected = sorted(eligible[:3], key=lambda hit: (
                -self._answer_relevance(hit, plan), -hit.get("rrf_score", 0.0)
            ))
        return selected[:3]

    def ask(
        self,
        question: str,
        language_hint: str | None = None,
        top_k: int = 5,
        use_llm: bool = True,
        retrieval_mode: str = "hybrid_expansion",
        repair: bool = True,
    ) -> dict[str, Any]:
        plan = plan_query(question, language_hint)
        variants = plan["query_variants"] if retrieval_mode == "hybrid_expansion" else [question]
        hits = self.retriever.retrieve(
            variants, mode=retrieval_mode, top_k=top_k, language=plan["language"]
        )
        answer_language_hits = [
            hit for hit in hits if hit.get("answer_language") == plan["language"]
        ]
        verification = verify_evidence(plan, answer_language_hits, self.page_manifest)
        repaired = False
        if not verification["sufficient"] and repair:
            repaired = True
            reformulation = repair_query(plan)
            repaired_hits = self.retriever.retrieve(
                [*variants, reformulation],
                mode="hybrid_expansion",
                top_k=top_k,
                language=plan["language"],
            )
            hits = reciprocal_rank_fusion(
                [("initial", hits), ("query_repair", repaired_hits)],
                top_k=max(top_k, 5),
            )
            answer_language_hits = [
                hit for hit in hits if hit.get("answer_language") == plan["language"]
            ]
            verification = verify_evidence(plan, answer_language_hits, self.page_manifest)

        if not verification["sufficient"]:
            language_messages = {
                "en": "The available scheme documents do not provide enough evidence to answer this question.",
                "hi": "उपलब्ध योजना दस्तावेज़ों में इस प्रश्न का उत्तर देने के लिए पर्याप्त प्रमाण नहीं है।",
                "mr": "उपलब्ध योजना दस्तऐवजांत या प्रश्नाचे उत्तर देण्यासाठी पुरेसा पुरावा नाही.",
            }
            return {
                "question": question,
                "language": plan["language"],
                "language_name": {"en": "English", "hi": "Hindi", "mr": "Marathi"}[plan["language"]],
                "intent": plan["intent"],
                "entities": plan["entities"],
                "answer": language_messages[plan["language"]],
                "abstained": True,
                "citations": [],
                "evidence": hits[:top_k],
                "verification": {
                    **verification,
                    "status": "insufficient evidence",
                    "repair_attempted": repaired,
                },
                "retrieval": {
                    "method": retrieval_mode,
                    "top_k": top_k,
                    "data_backend": self.data_backend,
                    "embedding_backend": self.retriever.index_metadata.get("backend"),
                    "bm25": "BM25 Okapi",
                    "query_variants": plan["query_variants"],
                },
                "answer_mode": "abstention",
            }

        answer_hits = self._answer_sources(hits, plan)
        generated = generate_answer(question, plan["language"], answer_hits, use_llm=use_llm)
        used_ids = set(generated.get("used_chunk_ids", []))
        used_hits = [hit for hit in answer_hits if hit["chunk_id"] in used_ids]
        citations = self._citations_for(used_hits)
        answer_support = verify_answer_support(generated["answer"], used_hits)
        if not answer_support["supported"]:
            language_messages = {
                "en": "I cannot provide an answer because the proposed response did not pass the evidence support check.",
                "hi": "प्रस्तावित उत्तर प्रमाण समर्थन जाँच में सफल नहीं हुआ, इसलिए मैं उत्तर नहीं दे सकता।",
                "mr": "प्रस्तावित उत्तर पुरावा तपासणीत समर्थित ठरले नाही, त्यामुळे मी उत्तर देऊ शकत नाही.",
            }
            return {
                "question": question,
                "language": plan["language"],
                "language_name": {"en": "English", "hi": "Hindi", "mr": "Marathi"}[plan["language"]],
                "intent": plan["intent"],
                "entities": plan["entities"],
                "answer": language_messages[plan["language"]],
                "abstained": True,
                "citations": [],
                "evidence": hits[:top_k],
                "verification": {
                    **verification,
                    "status": "answer support check failed",
                    "answer_support": answer_support,
                    "repair_attempted": repaired,
                },
                "retrieval": {
                    "method": retrieval_mode,
                    "top_k": top_k,
                    "data_backend": self.data_backend,
                    "embedding_backend": self.retriever.index_metadata.get("backend"),
                    "bm25": "BM25 Okapi",
                },
                "answer_mode": "abstention",
            }
        return {
            "question": question,
            "language": plan["language"],
            "language_name": {"en": "English", "hi": "Hindi", "mr": "Marathi"}[plan["language"]],
            "intent": plan["intent"],
            "entities": plan["entities"],
            "answer": generated["answer"],
            "answer_mode": generated["mode"],
            "llm_error": generated.get("llm_error"),
            "abstained": False,
            "citations": citations,
            "evidence": hits[:top_k],
            "verification": {
                **verification,
                "status": "sufficient",
                "answer_support": answer_support,
                "repair_attempted": repaired,
            },
            "retrieval": {
                "method": retrieval_mode,
                "top_k": top_k,
                "data_backend": self.data_backend,
                "embedding_backend": self.retriever.index_metadata.get("backend"),
                "bm25": "BM25 Okapi",
                "query_variants": plan["query_variants"],
                "translation_method": plan["translation_method"],
            },
        }
