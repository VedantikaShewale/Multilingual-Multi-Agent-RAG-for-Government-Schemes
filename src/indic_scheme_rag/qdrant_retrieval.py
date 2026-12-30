"""Read-only dense search against the teammate's existing Qdrant collection."""

from __future__ import annotations

import os
from typing import Any

from indic_scheme_rag.embedding import EmbeddingEngine
from indic_scheme_rag.scheme_data import adapt_chunk_record


class QdrantDenseRetriever:
    def __init__(
        self,
        client: Any | None = None,
        embedding_engine: EmbeddingEngine | Any | None = None,
        collection_name: str | None = None,
        expected_dimension: int = 1024,
    ):
        self.collection_name = collection_name or os.getenv("QDRANT_COLLECTION", "schemes")
        self.expected_dimension = expected_dimension
        self.client = client or self._create_client()
        self.vector_name: str | None = None
        self.collection_info = self._inspect_collection()
        try:
            self.embedding_engine = embedding_engine or EmbeddingEngine(backend="bge-m3")
        except Exception:
            raise RuntimeError(
                "Could not load BGE-M3. Install the optional cloud requirements and allow the model weights to download."
            ) from None
        backend = str(getattr(self.embedding_engine, "backend", ""))
        if not backend.startswith("bge-m3/") and not getattr(self.embedding_engine, "allow_test_backend", False):
            raise RuntimeError("The real Qdrant collection requires BGE-M3 query embeddings.")

    @staticmethod
    def _create_client() -> Any:
        url = os.getenv("QDRANT_CLUSTER_URL", "")
        api_key = os.getenv("QDRANT_API_KEY", "")
        if not url or not api_key:
            raise RuntimeError("Qdrant is selected but QDRANT_CLUSTER_URL and QDRANT_API_KEY are not configured locally.")
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError("Install the optional cloud requirements to use Qdrant (qdrant-client).") from exc
        try:
            return QdrantClient(url=url, api_key=api_key, timeout=12)
        except Exception:
            raise RuntimeError("Could not initialize the Qdrant client; verify local configuration and connectivity.") from None

    @staticmethod
    def _distance_name(value: Any) -> str:
        return str(getattr(value, "name", value)).split(".")[-1].lower()

    def _inspect_collection(self) -> Any:
        try:
            info = self.client.get_collection(collection_name=self.collection_name)
        except Exception:
            raise RuntimeError(
                f"Could not inspect the existing Qdrant collection '{self.collection_name}'. It was not created or modified."
            ) from None
        try:
            vectors = info.config.params.vectors
            if isinstance(vectors, dict):
                requested = os.getenv("QDRANT_VECTOR_NAME")
                if requested:
                    if requested not in vectors:
                        raise RuntimeError(f"Configured QDRANT_VECTOR_NAME '{requested}' is absent from the collection.")
                    self.vector_name = requested
                    config = vectors[requested]
                elif len(vectors) == 1:
                    self.vector_name, config = next(iter(vectors.items()))
                else:
                    raise RuntimeError("The Qdrant collection has multiple named vectors; set QDRANT_VECTOR_NAME explicitly.")
            else:
                config = vectors
            size = int(config.size)
            distance = self._distance_name(config.distance)
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError("Could not read the Qdrant vector configuration. No collection changes were made.") from None
        if size != self.expected_dimension:
            raise RuntimeError(
                f"Qdrant collection vector size is {size}; BGE-M3 query vectors are expected to be {self.expected_dimension}."
            )
        if distance != "cosine":
            raise RuntimeError(f"Qdrant collection distance is '{distance}', expected cosine for the configured BGE-M3 index.")
        return info

    def search(self, query: str, language: str, top_k: int = 5) -> list[dict[str, Any]]:
        if language not in {"en", "hi", "mr"}:
            raise ValueError(f"Unsupported Qdrant language filter: {language}")
        vector = self.embedding_engine.encode([query])[0]
        if len(vector) != self.expected_dimension:
            raise RuntimeError(
                f"BGE-M3 returned {len(vector)} dimensions but Qdrant expects {self.expected_dimension}."
            )
        try:
            from qdrant_client.models import FieldCondition, Filter, MatchValue
        except ImportError as exc:
            raise RuntimeError("Install qdrant-client to issue Qdrant searches.") from exc
        query_filter = Filter(must=[FieldCondition(key="language", match=MatchValue(value=language))])
        kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "query": vector.tolist(),
            "query_filter": query_filter,
            "limit": top_k,
            "with_payload": True,
        }
        if self.vector_name:
            kwargs["using"] = self.vector_name
        try:
            points = self.client.query_points(**kwargs).points
        except Exception:
            raise RuntimeError("Qdrant dense search failed; verify collection access and network connectivity.") from None
        result = []
        for point in points:
            payload = point.payload or {}
            try:
                hit = adapt_chunk_record(payload)
            except ValueError:
                # A malformed payload is not treated as citable evidence.
                continue
            hit["dense_score"] = float(point.score)
            result.append(hit)
        return result
