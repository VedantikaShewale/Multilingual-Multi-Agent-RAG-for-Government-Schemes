from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from indic_scheme_rag.neon_store import CHUNK_COLUMNS, PARENT_COLUMNS, NeonStore
from indic_scheme_rag.qdrant_retrieval import QdrantDenseRetriever
from indic_scheme_rag.rag_pipeline import RAGEngine
from indic_scheme_rag.real_hybrid_retrieval import RealHybridRetriever
from indic_scheme_rag.scheme_data import adapt_chunk_record


def _record(language: str, suffix: str) -> dict[str, Any]:
    text = {
        "en": "Applicants aged 18 to 25 with annual household income below 200000 may apply.",
        "hi": "18 से 25 वर्ष के आवेदक जिनकी वार्षिक पारिवारिक आय 200000 से कम है आवेदन कर सकते हैं।",
        "mr": "18 ते 25 वयोगटातील आणि वार्षिक कौटुंबिक उत्पन्न 200000 पेक्षा कमी असलेले अर्ज करू शकतात.",
    }[language]
    return {
        "chunk_id": f"scheme-a::eligibility::{language}",
        "parent_id": f"scheme-a::eligibility::{language}",
        "scheme_id": "scheme-a",
        "language": language,
        "section": "eligibility",
        "section_label": {"en": "Eligibility", "hi": "पात्रता", "mr": "पात्रता"}[language],
        "scheme_name": {"en": "Example Support Scheme", "hi": "उदाहरण सहायता योजना", "mr": "उदाहरण सहाय्य योजना"}[language],
        "source_url": "https://www.myscheme.gov.in/schemes/scheme-a",
        "state": "Example State",
        "categories": ["Education"],
        "body": text,
        "text": f"Scheme: Example Support Scheme | Section: Eligibility\n{text}",
        "part": 0,
        "n_parts": 1,
        "suffix": suffix,
    }


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def fetchall(self) -> list[dict[str, Any]]:
        return self.rows


class _Connection:
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows
        self.statements: list[str] = []

    def __enter__(self) -> "_Connection":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def execute(self, sql: str, _params: tuple[Any, ...]) -> _Cursor:
        self.statements.append(sql)
        return _Cursor(self.rows)


class _Dense:
    collection_name = "schemes"
    expected_dimension = 1024

    def __init__(self) -> None:
        self.queries: list[tuple[str, str]] = []
        self.embedding_engine = SimpleNamespace(backend="bge-m3/test")

    def search(self, _query: str, language: str, _top_k: int) -> list[dict[str, Any]]:
        self.queries.append((_query, language))
        return [adapt_chunk_record(_record(language, "dense"))]


class _Neon:
    def __init__(self) -> None:
        self.rows = [adapt_chunk_record(_record(lang, "canonical")) for lang in ("en", "hi", "mr")]

    def validate_schema(self) -> dict[str, set[str]]:
        return {"parents": set(), "chunks": set()}

    def fetch_chunks(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        ids = set(chunk_ids)
        return [row for row in self.rows if row["chunk_id"] in ids]

    def attach_parent_context(self, hits: list[dict[str, Any]], answer_language: str) -> list[dict[str, Any]]:
        by_language = {row["language"]: row for row in self.rows}
        result = []
        for hit in hits:
            source = by_language.get(answer_language, hit)
            result.append({
                **hit,
                "answer_text": source["original_text"],
                "answer_language": source["language"],
                "parent_context_available": True,
                "language_support_missing": source["language"] != answer_language,
                "parent_context": source["original_text"],
                "source_reference_valid": True,
            })
        return result


class CloudAdapterTests(unittest.TestCase):
    def test_schema_adapter_preserves_reference_fields(self) -> None:
        row = _record("mr", "fixture")
        adapted = adapt_chunk_record(row)
        self.assertEqual(adapted["document_id"], "scheme-a")
        self.assertEqual(adapted["document_title"], row["scheme_name"])
        self.assertEqual(adapted["section_canonical"], "eligibility criteria")
        self.assertEqual(adapted["original_text"], row["body"])
        self.assertEqual(adapted["search_text"], row["text"])
        self.assertIsNone(adapted["page_number"])
        for key in ("scheme_id", "parent_id", "chunk_id", "language", "section", "source_url", "state", "categories"):
            self.assertEqual(adapted[key], row[key])

    def test_neon_access_uses_select_only_queries(self) -> None:
        rows = [{"chunk_id": "id", "parent_id": "parent", "body": "evidence"}]
        connection = _Connection(rows)
        store = NeonStore(database_url="configured-locally", connect_factory=lambda: connection)
        self.assertEqual(store.fetch_chunks(["id"]), rows)
        self.assertTrue(connection.statements[0].lstrip().upper().startswith("SELECT"))
        self.assertIn("FROM chunks", connection.statements[0])
        self.assertTrue(set(CHUNK_COLUMNS))
        self.assertTrue(set(PARENT_COLUMNS))

    def test_qdrant_collection_configuration_is_checked_without_mutation(self) -> None:
        vector = SimpleNamespace(size=1024, distance="Cosine")
        info = SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vector)))

        class ReadOnlyClient:
            def __init__(self) -> None:
                self.inspections = 0

            def get_collection(self, collection_name: str) -> Any:
                self.inspections += 1
                self.collection_name = collection_name
                return info

        class TestEmbedding:
            backend = "bge-m3/test"
            allow_test_backend = True

        client = ReadOnlyClient()
        retriever = QdrantDenseRetriever(client=client, embedding_engine=TestEmbedding())
        self.assertEqual(client.inspections, 1)
        self.assertEqual(client.collection_name, "schemes")
        self.assertEqual(retriever.expected_dimension, 1024)

        wrong_dimension_info = SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=768, distance="Cosine")))
        )

        class WrongDimensionClient:
            def get_collection(self, collection_name: str) -> Any:
                return wrong_dimension_info

        with self.assertRaisesRegex(RuntimeError, "vector size is 768"):
            QdrantDenseRetriever(
                client=WrongDimensionClient(),
                embedding_engine=TestEmbedding(),
            )

    def test_cross_lingual_retrieval_rehydrates_answer_language(self) -> None:
        rows = {lang: [adapt_chunk_record(_record(lang, "fixture"))] for lang in ("en", "hi", "mr")}
        dense = _Dense()
        retriever = RealHybridRetriever(chunks_by_language=rows, dense_retriever=dense, neon_store=_Neon())
        hits = retriever.retrieve(
            ["18 से 25 वर्ष के आवेदक आय सीमा?", "age income eligibility", "age income qualification repair"],
            mode="hybrid_expansion",
            top_k=5,
            language="hi",
        )
        self.assertTrue(hits)
        self.assertEqual(hits[0]["answer_language"], "hi")
        self.assertIn("scheme_id", hits[0])
        self.assertIn("source_url", hits[0])
        self.assertIn("rrf_score", hits[0])
        self.assertIn(("age income eligibility", "en"), dense.queries)
        self.assertIn(("age income qualification repair", "en"), dense.queries)

    def test_cloud_answer_source_sort_uses_canonical_section(self) -> None:
        engine = RAGEngine.__new__(RAGEngine)
        engine.data_backend = "neon_qdrant"
        hit = {
            "chunk_id": "id", "document_id": "scheme-a", "document_title": "Example Support Scheme",
            "section_heading": "Eligibility", "section_canonical": "eligibility criteria",
            "answer_language": "hi", "search_text": "age income eligibility", "rrf_score": 0.1,
        }
        selected = engine._answer_sources([hit], {
            "intents": ["eligibility"], "language": "hi", "important_terms": [],
            "support_query": "age income", "expanded_query": "age income eligibility",
        })
        self.assertEqual(selected, [hit])

    def test_cloud_rag_pipeline_returns_grounded_url_citation(self) -> None:
        rows = {lang: [adapt_chunk_record(_record(lang, "fixture"))] for lang in ("en", "hi", "mr")}
        retriever = RealHybridRetriever(chunks_by_language=rows, dense_retriever=_Dense(), neon_store=_Neon())
        with patch("indic_scheme_rag.rag_pipeline.RealHybridRetriever", return_value=retriever):
            engine = RAGEngine(data_backend="neon_qdrant")
            result = engine.ask(
                "What age and annual household income limits apply?",
                language_hint="en",
                use_llm=False,
                repair=False,
            )
        self.assertFalse(result["abstained"], result["verification"])
        self.assertTrue(result["citations"])
        self.assertEqual(result["citations"][0]["source_url"], "https://www.myscheme.gov.in/schemes/scheme-a")
        self.assertEqual(result["citations"][0]["section"], "Eligibility")
        self.assertIsNone(result["citations"][0]["page"])
        self.assertIsNotNone(result["evidence"][0]["rrf_score"])


if __name__ == "__main__":
    unittest.main()
