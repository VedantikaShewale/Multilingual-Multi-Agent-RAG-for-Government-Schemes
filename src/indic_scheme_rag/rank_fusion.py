"""Reciprocal Rank Fusion with chunk de-duplication and score transparency."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[dict[str, Any]]]],
    top_k: int = 5,
    rrf_k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = defaultdict(float)
    sources: dict[str, list[str]] = defaultdict(list)
    chunks: dict[str, dict[str, Any]] = {}
    dense_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}
    for label, ranked in ranked_lists:
        seen: set[str] = set()
        for rank, hit in enumerate(ranked, start=1):
            chunk_id = hit["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            chunks[chunk_id] = hit
            # Keep the best raw component score across query variants. These
            # are useful for inspecting the fused rank, but are not comparable
            # to one another and are not confidence estimates.
            if hit.get("dense_score") is not None:
                dense_scores[chunk_id] = max(dense_scores.get(chunk_id, float("-inf")), float(hit["dense_score"]))
            if hit.get("bm25_score") is not None:
                bm25_scores[chunk_id] = max(bm25_scores.get(chunk_id, float("-inf")), float(hit["bm25_score"]))
            scores[chunk_id] += (weights or {}).get(label, 1.0) / (rrf_k + rank)
            sources[chunk_id].append(label)
    output = []
    for chunk_id in sorted(scores, key=lambda cid: (-scores[cid], cid))[:top_k]:
        hit = {
            **chunks[chunk_id],
            "rrf_score": scores[chunk_id],
            "retrieved_by": sources[chunk_id],
            "score_breakdown": {"rrf": scores[chunk_id]},
        }
        if chunk_id in dense_scores:
            hit["dense_score"] = dense_scores[chunk_id]
            hit["score_breakdown"]["dense_similarity"] = dense_scores[chunk_id]
        if chunk_id in bm25_scores:
            hit["bm25_score"] = bm25_scores[chunk_id]
            hit["score_breakdown"]["bm25"] = bm25_scores[chunk_id]
        output.append(hit)
    return output
