"""BGE-M3 dense embeddings with a deterministic lightweight local fallback."""

from __future__ import annotations

import os
from typing import Any

import numpy as np


class EmbeddingEngine:
    def __init__(self, backend: str | None = None, model_name: str | None = None):
        self.backend = (backend or os.getenv("MVP_EMBEDDING_BACKEND", "local")).lower()
        self.model_name = model_name or os.getenv("MVP_EMBEDDING_MODEL", "BAAI/bge-m3")
        self.model: Any = None
        if self.backend in {"bge-m3", "auto"}:
            self._load_bge()
        else:
            self.backend = "local-charhash"

    def _load_bge(self) -> None:
        errors = []
        try:
            from FlagEmbedding import BGEM3FlagModel

            self.model = BGEM3FlagModel(self.model_name, use_fp16=False)
            self.backend = "bge-m3/FlagEmbedding"
            return
        except Exception as exc:
            errors.append(str(exc))
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
            self.backend = "bge-m3/sentence-transformers"
            return
        except Exception as exc:
            errors.append(str(exc))
        raise RuntimeError(
            "BGE-M3 was requested but could not be loaded. Install FlagEmbedding (recommended) "
            "or sentence-transformers and download BAAI/bge-m3. Details: " + " | ".join(errors)
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend.startswith("bge-m3/FlagEmbedding"):
            result = self.model.encode(texts, return_dense=True, max_length=8192)
            matrix = np.asarray(result["dense_vecs"], dtype=np.float32)
        elif self.backend.startswith("bge-m3/sentence-transformers"):
            matrix = np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        else:
            from sklearn.feature_extraction.text import HashingVectorizer

            vectorizer = HashingVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                n_features=4096,
                alternate_sign=False,
                norm="l2",
                dtype=np.float32,
            )
            matrix = vectorizer.transform(texts).toarray().astype(np.float32, copy=False)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def metadata(self) -> dict[str, str]:
        return {"backend": self.backend, "model": self.model_name if self.backend.startswith("bge-m3/") else "sklearn HashingVectorizer (char 2-5 grams)"}
