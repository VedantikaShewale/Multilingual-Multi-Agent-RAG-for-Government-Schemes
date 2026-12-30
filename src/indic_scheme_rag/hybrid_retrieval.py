"""Unicode-aware BM25 index used by the real multilingual retriever."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np


def tokenize(text: str) -> list[str]:
    """Tokenize Latin and Devanagari text while normalizing Devanagari digits."""
    text = text.lower().translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    return re.findall(r"[\w]+", text, flags=re.UNICODE)


class BM25Index:
    """Small in-memory Okapi BM25 index for one language corpus."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(text) for text in texts]
        self.lengths = [len(items) for items in self.tokens]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))
        document_frequency: Counter[str] = Counter()
        for terms in self.tokens:
            document_frequency.update(set(terms))
        count = len(self.tokens)
        self.idf = {
            term: math.log(1 + (count - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def scores(self, query: str) -> np.ndarray:
        terms = tokenize(query)
        output = np.zeros(len(self.tokens), dtype=np.float32)
        if not terms:
            return output
        query_terms = Counter(terms)
        for i, doc_terms in enumerate(self.tokens):
            freq = Counter(doc_terms)
            length = self.lengths[i]
            norm = self.k1 * (1 - self.b + self.b * length / max(1e-6, self.avg_length))
            score = 0.0
            for term, query_frequency in query_terms.items():
                term_frequency = freq.get(term, 0)
                if term_frequency:
                    score += self.idf.get(term, 0.0) * (
                        term_frequency * (self.k1 + 1) / (term_frequency + norm)
                    ) * min(query_frequency, 2)
            output[i] = score
        return output
