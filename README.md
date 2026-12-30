# Cross-Lingual Indic Scheme RAG

A research prototype for English, Hindi, and Marathi scheme retrieval and evidence-grounded question answering. The active Streamlit app uses the real multilingual scheme corpus, BGE-M3 with the existing Qdrant Cloud collection, local BM25 with Reciprocal Rank Fusion, and read-only Neon PostgreSQL parent/chunk context.

This prototype does not independently verify scheme facts or translation quality. Use the cited source URL for important eligibility, benefit, document, and deadline details. It is not a production service, and no real-corpus performance result is claimed until a manually verified evaluation set is available.

## Project layout

```text
app.py                         Streamlit entry point
main.py                        CLI entry point
src/indic_scheme_rag/          Reusable RAG package
external/MultiLingual-Rag/     Unmodified teammate checkout and source corpus
evaluation/                    Metrics and real-corpus evaluation runner
tests/                         Offline integration tests with mocked cloud services
```

The external checkout is ignored by the project Git repository. Keep its files intact; the app reads its JSONL corpus without copying it into a second data directory.

## Data and schema

The JSONL files are expected at `external/MultiLingual-Rag/chunks/` by default (or at `MVP_SCHEME_DATA_DIR`):

- `chunks_en.jsonl`, `chunks_hi.jsonl`, `chunks_mr.jsonl`
- `parents_en.jsonl`, `parents_hi.jsonl`, `parents_mr.jsonl`

The adapter maps `scheme_id` to `document_id`, `scheme_name` to `document_title`, `section_label` to the display heading, and `body`/`text` to answer/search text. It preserves `scheme_id`, `parent_id`, `chunk_id`, language, section slug, source URL, state, and categories. These records have no PDF page numbers, so citations identify the source URL and section.

The checked local snapshot contains 5,520 English chunks across 986 schemes, and 4,746 chunks each in Hindi and Marathi across 866 schemes. Integrity validation found no duplicate IDs, dangling parent links, mismatched parent metadata, empty bodies, missing source URLs, or invalid source URL shapes. There are 120 English schemes without Hindi and Marathi records. Translation/fact consistency should be reviewed against the source pages before research claims.

The teammate repository does not provide BM25. This app reuses the project's existing Unicode-aware BM25 implementation over the local JSONL chunks; it does not build or upload vectors.

## Configuration

Python 3.10 or newer is required. Install the core and optional cloud packages:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-cloud.txt
python -m pip install -e .
```

Use `.env.example` as a key-name template and set rotated credentials in the root `.env`:

```env
DATABASE_URL=<Neon PostgreSQL connection string>
QDRANT_CLUSTER_URL=<Qdrant HTTPS cluster endpoint>
QDRANT_API_KEY=<Qdrant API token>
MVP_DATA_BACKEND=neon_qdrant
MVP_EMBEDDING_BACKEND=bge-m3
QDRANT_COLLECTION=schemes
MVP_SCHEME_DATA_DIR=external/MultiLingual-Rag/chunks
```

The app loads `.env` with `python-dotenv` and never prints configuration values. `.env` is excluded by `.gitignore`; do not commit or share it. BGE-M3 weights download on first use if not cached. CPU inference works but may be slower; a GPU can help.

Before running, confirm that the existing Neon database has the `parents` and `chunks` tables from the teammate's schema and the existing Qdrant collection contains 1024-dimensional cosine vectors made with BGE-M3. Set `QDRANT_VECTOR_NAME` only if the collection uses named vectors. If the collection has another name, set `QDRANT_COLLECTION` accordingly.

## Run

Check the local JSONL relationships and URL metadata without connecting to either service:

```powershell
python main.py validate-real-data
```

Start Streamlit:

```powershell
streamlit run app.py
```

Or ask from the CLI:

```powershell
python main.py ask "Which documents are required for this scheme?" --language en
python main.py ask "इस योजना के लिए कौन से दस्तावेज़ आवश्यक हैं?" --language hi
python main.py ask "या योजनेसाठी कोणती कागदपत्रे आवश्यक आहेत?" --language mr
```

## Implemented query path

```mermaid
flowchart LR
  Q[English / Hindi / Marathi query] --> PLAN[Language and intent planning<br/>original + glossary expansion]
  PLAN --> EMB[BGE-M3 query embedding]
  EMB --> QD[Read-only Qdrant search<br/>language filter]
  PLAN --> BM[Local BM25 over JSONL]
  QD --> RRF[Reciprocal Rank Fusion]
  BM --> RRF
  RRF --> PG[Read-only Neon lookup<br/>canonical chunks + localized parent]
  PG --> VER[Evidence and source URL verification]
  VER -->|sufficient| GEN[Grounded answer in query language]
  VER -->|insufficient| ABS[Abstain]
  GEN --> UI[Streamlit answer, citations,<br/>retrieval scores]
  ABS --> UI
```

The app only queries the existing Neon tables and searches the existing Qdrant collection. It does not create or update database tables, upload embeddings, recreate collections, or upsert points. Startup verifies Neon columns and Qdrant vector size/distance before searching. Retrieval scores are ranking signals, not calibrated confidence or proof of answer correctness.

## Evaluation and limitations

The available automated checks cover schema mapping, read-only query behavior, Qdrant configuration checks, multilingual parent context, citation format, and the RAG pipeline using mocked cloud clients. They do not establish answer quality on the real corpus. No synthetic question set or synthetic evaluation results are included. Add a manually verified question set at `evaluation/test_questions.json` before reporting real-corpus metrics. Each question should include `question_id`, `language`, `question`, `answerable`, and `relevant_sources`; each source should include `document_id`, `section`, and `page` (use `null` when the source corpus has no page numbers).

Run the evaluation only after that set has been checked against the cited source pages:

```powershell
python -m evaluation.evaluate
```

The evaluator compares dense-only, BM25-only, hybrid RRF, and hybrid RRF with query expansion. It writes results to `evaluation/evaluation_results/` and does not invent a question set or scores.

The local query planner uses a small Hindi/Marathi glossary for English expansion. BGE-M3 and language-specific records provide additional multilingual retrieval, but the glossary is not a general-purpose translation system. Missing language versions, absent sections, source changes, and inconsistent translations can lead to abstention or incorrect evidence; review cited sources.
