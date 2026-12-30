"""Streamlit UI for read-only multilingual scheme retrieval."""

from __future__ import annotations

import os
from importlib.util import find_spec
from urllib.parse import urlparse

import streamlit as st

from main import load_dotenv_if_present
from indic_scheme_rag.rag_pipeline import RAGEngine

load_dotenv_if_present()
st.set_page_config(page_title="Indic Scheme RAG", page_icon="🌐", layout="wide")

st.markdown("""
<style>
.subtle { color: #667085; font-size: .95rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_engine() -> RAGEngine:
    return RAGEngine(data_backend="neon_qdrant")


st.title("Cross-Lingual Indic Scheme RAG")
st.markdown("Multilingual retrieval over the configured scheme corpus, with evidence verification and source URL citations.")


required_settings = ("DATABASE_URL", "QDRANT_CLUSTER_URL", "QDRANT_API_KEY")
missing_settings = [name for name in required_settings if not os.getenv(name)]
configuration_issues = list(missing_settings)
if missing_settings:
    st.warning("Configure the required settings in the root .env file: " + ", ".join(missing_settings))
database_url = urlparse(os.getenv("DATABASE_URL", ""))
if os.getenv("DATABASE_URL") and (database_url.scheme not in {"postgres", "postgresql"} or not database_url.hostname):
    configuration_issues.append("DATABASE_URL format")
qdrant_endpoint = urlparse(os.getenv("QDRANT_CLUSTER_URL", ""))
if os.getenv("QDRANT_CLUSTER_URL") and (qdrant_endpoint.scheme != "https" or not qdrant_endpoint.hostname):
    configuration_issues.append("QDRANT_CLUSTER_URL format")
    st.warning("QDRANT_CLUSTER_URL must be the HTTPS cluster endpoint. Keep the API token in QDRANT_API_KEY.")
qdrant_key = os.getenv("QDRANT_API_KEY", "")
if qdrant_key.startswith(("http://", "https://")):
    configuration_issues.append("QDRANT_API_KEY format")
    st.warning("QDRANT_API_KEY should contain the token; put the HTTPS cluster endpoint in QDRANT_CLUSTER_URL.")
if not find_spec("psycopg"):
    configuration_issues.append("psycopg dependency")
if not find_spec("qdrant_client"):
    configuration_issues.append("qdrant-client dependency")
if "psycopg dependency" in configuration_issues or "qdrant-client dependency" in configuration_issues:
    st.warning("Install the cloud connector dependencies with: python -m pip install -r requirements-cloud.txt")

with st.sidebar:
    st.header("Data and retrieval")
    st.caption("Backend: Neon PostgreSQL + Qdrant Cloud (read-only)")
    st.caption("Languages: English, Hindi, Marathi")
    st.caption("Retrieval: BGE-M3 + Qdrant + local BM25 + RRF")
    st.caption("Top-k: 5 chunks")
    st.caption("Answering: evidence-only, with abstention")
    st.caption("Sources: section citations and original scheme URLs")
    st.caption("Optional OpenAI answer generation uses OPENAI_API_KEY from .env.")

question = st.text_area(
    "Ask a question",
    placeholder="Ask about eligibility, benefits, required documents, or application steps.\nपात्रता, लाभ, आवश्यक दस्तावेज़ या आवेदन प्रक्रिया पूछें।\nपात्रता, लाभ, आवश्यक कागदपत्रे किंवा अर्ज प्रक्रियेबद्दल विचारा.",
    height=110,
)
col1, col2 = st.columns([1, 5])
with col1:
    ask_clicked = st.button("Find answer", type="primary", width="stretch")

if ask_clicked:
    if not question.strip():
        st.warning("Enter a question in English, Hindi, or Marathi.")
    elif configuration_issues:
        st.error("Cloud configuration is incomplete or invalid. No database or vector search was attempted.")
    else:
        try:
            with st.spinner("Planning the query, retrieving evidence, and checking citations..."):
                engine = get_engine()
                result = engine.ask(question.strip())
            st.subheader("Answer")
            st.caption(f"Detected language: {result['language_name']} | Intent: {result['intent']} | Answer mode: {result.get('answer_mode', 'abstention')}")
            if result["abstained"]:
                st.warning(result["answer"])
            else:
                st.markdown(result["answer"])
                if result.get("llm_error"):
                    st.info("The configured answer provider was unavailable; this answer uses the local extractive mode.")
            st.subheader("Evidence verification")
            status = result["verification"]
            coverage = float(status.get("coverage", 0.0))
            st.metric("Query-term evidence coverage", f"{coverage:.1%}")
            st.caption("Verifier heuristic: the share of distinguishing query terms found in retrieved evidence. This is not a probability or proof of correctness.")
            st.write({
                "status": status["status"],
                "relevant evidence": status.get("relevant"),
                "sufficient evidence": status.get("sufficient"),
                "source/page references valid": status.get("source_refs_valid"),
                "repair attempted": status.get("repair_attempted"),
            })
            st.subheader("Sources")
            if result["citations"]:
                for citation in result["citations"]:
                    if citation.get("source_url"):
                        url = citation["source_url"]
                        st.markdown(
                            f"- **{citation['document_title']}** - {citation['section']} "
                            f"({citation.get('language', 'unknown')}) · [`{citation.get('scheme_id') or citation['document_id']}`]({url})"
                        )
                    else:
                        st.markdown(
                            f"- **{citation['document_title']}** - {citation['section']} "
                            f"(`{citation['scheme_id'] or citation['document_id']}`)"
                        )
            else:
                st.caption("No citation is emitted when evidence is insufficient.")
            st.subheader("Retrieval method")
            st.write(result["retrieval"])
            st.subheader("Evidence scores")
            st.caption("RRF is a rank-fusion score: higher-ranked results score higher. Dense cosine and BM25 use different scales. None of these scores is a probability of correctness.")
            if result["evidence"]:
                top_hit = result["evidence"][0]
                if top_hit.get("rrf_score") is not None:
                    st.metric("Top evidence score (RRF)", f"{top_hit['rrf_score']:.5f}")
                elif top_hit.get("dense_score") is not None:
                    st.metric("Top evidence score (dense cosine)", f"{top_hit['dense_score']:.5f}")
                elif top_hit.get("bm25_score") is not None:
                    st.metric("Top evidence score (BM25)", f"{top_hit['bm25_score']:.5f}")
            score_rows = []
            for hit in result["evidence"]:
                score_rows.append({
                    "RRF evidence score": f"{hit['rrf_score']:.5f}" if hit.get("rrf_score") is not None else "—",
                    "Document": hit["document_title"],
                    "Section": hit["section_heading"],
                    "Language": hit.get("answer_language", hit.get("language", "—")),
                    "Source URL": hit.get("source_url", "—"),
                    "Dense cosine": f"{hit['dense_score']:.5f}" if hit.get("dense_score") is not None else "—",
                    "BM25": f"{hit['bm25_score']:.5f}" if hit.get("bm25_score") is not None else "—",
                })
            if score_rows:
                st.dataframe(score_rows, width="stretch", hide_index=True)
            else:
                st.caption("No evidence chunks were retrieved.")
            with st.expander(f"Retrieved evidence ({len(result['evidence'])} chunks)", expanded=False):
                st.caption("RRF is a rank-fusion evidence score (higher ranks are better); it is not a confidence probability. Dense cosine and BM25 scores use different scales.")
                for hit in result["evidence"]:
                    location = hit.get("answer_language", hit.get("language", "unknown"))
                    st.markdown(
                        f"**{hit['document_title']}** - {hit['section_heading']} - {location} "
                        f"| `{hit['chunk_id']}`"
                    )
                    if hit.get("source_url"):
                        st.markdown(f"[Open source scheme]({hit['source_url']})")
                    scores = []
                    if hit.get("rrf_score") is not None:
                        scores.append(f"RRF evidence score: {hit['rrf_score']:.5f}")
                    if hit.get("dense_score") is not None:
                        scores.append(f"dense cosine: {hit['dense_score']:.5f}")
                    if hit.get("bm25_score") is not None:
                        scores.append(f"BM25: {hit['bm25_score']:.5f}")
                    if scores:
                        st.caption(" | ".join(scores))
                    elif hit.get("reconstructed_neighbor"):
                        st.caption("Context-only neighboring chunk; no direct retrieval score.")
                    st.write(hit.get("answer_text") or hit["original_text"])
                    if hit.get("retrieved_by"):
                        st.caption("RRF sources: " + ", ".join(hit["retrieved_by"]))
                    st.divider()
        except Exception as exc:
            # Never render exception strings: cloud driver diagnostics may include configuration details.
            st.error("The scheme knowledge base is unavailable or misconfigured. Check the local settings and read-only service access.")

st.markdown("<p class='subtle'>Research prototype. Answers depend on the configured source snapshot and may not reflect later updates.</p>", unsafe_allow_html=True)
