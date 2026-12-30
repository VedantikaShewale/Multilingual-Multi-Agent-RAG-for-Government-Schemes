"""Qdrant dense + existing local BM25 + RRF over the reference scheme collection."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from indic_scheme_rag.hybrid_retrieval import BM25Index
from indic_scheme_rag.neon_store import NeonStore
from indic_scheme_rag.qdrant_retrieval import QdrantDenseRetriever
from indic_scheme_rag.rank_fusion import reciprocal_rank_fusion
from indic_scheme_rag.scheme_data import LANGUAGES, adapt_chunk_record, load_multilingual_chunks


class RealHybridRetriever:
    def __init__(
        self,
        chunks_by_language: dict[str, list[dict[str, Any]]] | None = None,
        dense_retriever: Any | None = None,
        neon_store: NeonStore | Any | None = None,
    ):
        self.chunks_by_language = chunks_by_language or load_multilingual_chunks()
        self.chunks = [chunk for language in LANGUAGES for chunk in self.chunks_by_language.get(language, [])]
        self.chunk_lookup = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.bm25 = {
            language: BM25Index([chunk["search_text"] for chunk in self.chunks_by_language.get(language, [])])
            for language in LANGUAGES
        }
        self.neon = neon_store or NeonStore()
        # Validate the relational read path first so a missing/incompatible Neon
        # configuration fails before BGE-M3 weights are downloaded or Qdrant is queried.
        self.neon.validate_schema()
        self.dense_retriever = dense_retriever or QdrantDenseRetriever()
        self.index_metadata = {
            "backend": "bge-m3/qdrant",
            "collection": getattr(self.dense_retriever, "collection_name", "schemes"),
            "dimension": getattr(self.dense_retriever, "expected_dimension", 1024),
            "distance": "cosine",
            "languages": {lang: len(self.chunks_by_language.get(lang, [])) for lang in LANGUAGES},
        }

    def _bm25(self, query: str, language: str, top_k: int) -> list[dict[str, Any]]:
        chunks = self.chunks_by_language.get(language, [])
        index = self.bm25.get(language)
        if not chunks or index is None:
            return []
        scores = index.scores(query)
        order = np.argsort(-scores)[:top_k]
        return [
            {**chunks[int(i)], "bm25_score": float(scores[i]), "rank": rank}
            for rank, i in enumerate(order, start=1)
            if scores[i] > 0
        ]

    @staticmethod
    def _deduplicate_sections(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge same scheme/section hits returned from multiple language indexes."""
        by_section: dict[tuple[str, str], dict[str, Any]] = {}
        for hit in hits:
            key = (str(hit.get("scheme_id") or ""), str(hit.get("section") or ""))
            previous = by_section.get(key)
            if previous is None:
                by_section[key] = dict(hit)
                continue
            previous["retrieved_by"] = list(dict.fromkeys([*previous.get("retrieved_by", []), *hit.get("retrieved_by", [])]))
            for field in ("dense_score", "bm25_score"):
                values = [value for value in (previous.get(field), hit.get(field)) if value is not None]
                if values:
                    previous[field] = max(values)
        def score(hit: dict[str, Any]) -> float:
            return float(hit.get("rrf_score", hit.get("dense_score", hit.get("bm25_score", 0.0))))

        return sorted(by_section.values(), key=lambda hit: (-score(hit), hit.get("chunk_id", "")))

    def retrieve(
        self,
        query_variants: list[str],
        mode: str = "hybrid_expansion",
        top_k: int = 5,
        language: str = "en",
    ) -> list[dict[str, Any]]:
        if language not in LANGUAGES:
            raise ValueError(f"Unsupported query language: {language}")
        variants = list(dict.fromkeys(query.strip() for query in query_variants if query.strip()))
        if not variants:
            return []
        targets: list[tuple[str, str, float]] = [(language, variants[0], 1.0)]
        expanded_variants = variants[1:]
        if expanded_variants:
            # Keep the original query in its detected language. Search every generated
            # expansion against English records so a query-repair variant does not replace
            # the initial translation. Neon parent lookup restores localized answer context.
            weight = (0.7 if language != "en" else 0.5) / len(expanded_variants)
            targets.extend(("en", query, weight) for query in expanded_variants)

        ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
        weights: dict[str, float] = {}
        for index, (target_language, query, weight) in enumerate(targets, start=1):
            suffix = f"{target_language}_q{index}"
            if mode in {"dense", "hybrid", "hybrid_expansion"}:
                label = f"dense_{suffix}"
                ranked_lists.append((label, self.dense_retriever.search(query, target_language, top_k)))
                weights[label] = weight
            if mode in {"bm25", "hybrid", "hybrid_expansion"}:
                label = f"bm25_{suffix}"
                ranked_lists.append((label, self._bm25(query, target_language, top_k)))
                weights[label] = weight
        if mode not in {"dense", "bm25", "hybrid", "hybrid_expansion"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if mode in {"dense", "bm25"}:
            component = "dense_score" if mode == "dense" else "bm25_score"
            best_by_chunk: dict[str, dict[str, Any]] = {}
            for label, ranked in ranked_lists:
                for hit in ranked:
                    chunk_id = hit["chunk_id"]
                    previous = best_by_chunk.get(chunk_id)
                    if previous is None or float(hit.get(component, 0.0)) > float(previous.get(component, 0.0)):
                        best_by_chunk[chunk_id] = {**hit, "retrieved_by": [label]}
                    elif label not in previous.get("retrieved_by", []):
                        previous["retrieved_by"].append(label)
            candidates = sorted(best_by_chunk.values(), key=lambda hit: (-float(hit.get(component, 0.0)), hit["chunk_id"]))
            fused = candidates[:max(top_k * 3, top_k)]
        else:
            fused = reciprocal_rank_fusion(ranked_lists, top_k=max(top_k * 3, top_k), weights=weights)
        deduplicated = self._deduplicate_sections(fused)[:top_k]
        canonical_rows = self.neon.fetch_chunks([hit["chunk_id"] for hit in deduplicated])
        canonical = {row["chunk_id"]: row for row in canonical_rows}
        # Neon is the canonical chunk/metadata store; Qdrant-only points are not cited.
        hydrated = []
        for hit in deduplicated:
            row = canonical.get(hit["chunk_id"])
            if row is None:
                continue
            merged = adapt_chunk_record(row)
            merged.update({k: hit[k] for k in ("rrf_score", "dense_score", "bm25_score", "retrieved_by", "score_breakdown") if k in hit})
            hydrated.append(merged)
        return self.neon.attach_parent_context(hydrated, answer_language=language)
