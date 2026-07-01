# Enterprise Knowledge Base Q&A — RAG System

A full end-to-end Retrieval-Augmented Generation (RAG) system for answering
questions over an internal knowledge base, built to double as a **learning
lab for advanced RAG techniques**. Upload documents, ask questions, and flip
individual technique toggles on/off to see exactly how each one changes
retrieval and the final answer.

```
┌─────────────┐      REST API      ┌──────────────────┐
│  React UI   │ <----------------> │  FastAPI backend │
│ (Vite)      │                    │  RAG pipeline     │
└─────────────┘                    └────────┬──────────┘
                                             │
                     ┌───────────────────────┼────────────────────────┐
                     │                       │                        │
              FAISS vector store       BM25 keyword index      LLM (Anthropic/
              (dense embeddings)       (sparse retrieval)       OpenAI/none)
```

## What's included

| Layer | Tech |
|---|---|
| Frontend | React 18 + Vite, plain CSS (no framework lock-in) |
| Backend | FastAPI (Python) |
| Embeddings | `sentence-transformers` (local, free, runs on CPU) |
| Vector store | FAISS (in-process, persisted to disk) |
| Sparse retrieval | BM25 (`rank_bm25`) |
| Reranker | Cross-encoder (`sentence-transformers`) |
| LLM | Anthropic Claude or OpenAI (pluggable), or a no-key extractive fallback |

## Advanced RAG techniques implemented

1. **Hybrid Search** — dense (FAISS) + sparse (BM25) fused with Reciprocal Rank Fusion.
2. **Query Expansion** — LLM rewrites vague questions into clearer search queries.
3. **HyDE** (Hypothetical Document Embeddings) — embeds a hypothetical answer instead of the raw question.
4. **Multi-Query Retrieval** — generates several rephrasings and merges results for better recall.
5. **Cross-Encoder Reranking** — a slower, far more accurate model re-scores the top candidates.
6. **Contextual Compression** — trims each chunk down to only the sentences relevant to the question.
7. **Small-to-Big (Parent/Child) Retrieval** — searches small precise chunks, hands the LLM larger parent chunks for full context.

See `LEARNING_GUIDE.md` for a deeper explanation of each technique, when to use it, and its trade-offs.

## Quick start (local, no Docker)

### 1. Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY (or OPENAI_API_KEY + LLM_PROVIDER=openai)

uvicorn app.main:app --reload --port 8000
```

The first request will download the embedding model (`all-MiniLM-L6-v2`, ~90MB)
and the reranker model (`ms-marco-MiniLM-L-6-v2`, ~70MB) from HuggingFace —
this machine needs internet access once for that.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 — it proxies `/api` calls to `localhost:8000`.

## Quick start (Docker)

```bash
cp backend/.env.example backend/.env
# edit backend/.env with your API key

docker compose up --build
```

- Frontend: http://localhost:3000
- Backend docs (Swagger UI): http://localhost:8000/docs

## Using it without any LLM API key

Set `LLM_PROVIDER=none` in `.env` (or just leave both API keys blank). The
pipeline still runs retrieval, hybrid search, reranking, etc. in full — you'll
just get a "retrieval-only" stub instead of a generated answer, with the
actual retrieved passages shown in the Sources panel. This is enough to learn
and demo every retrieval technique for free.

## Project structure

```
rag-project/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app + CORS + startup
│   │   ├── config.py               # all tunables in one place
│   │   ├── models/schemas.py       # Pydantic request/response models
│   │   ├── core/
│   │   │   ├── document_loader.py  # pdf/docx/txt/md text extraction
│   │   │   ├── chunking.py         # recursive + parent-child chunking
│   │   │   ├── embeddings.py       # sentence-transformers wrapper
│   │   │   ├── vector_store.py     # FAISS store + persistence
│   │   │   ├── bm25_store.py       # BM25 sparse retrieval
│   │   │   ├── hybrid_retriever.py # Reciprocal Rank Fusion
│   │   │   ├── reranker.py         # cross-encoder reranking
│   │   │   ├── query_transform.py  # expansion, HyDE, multi-query
│   │   │   ├── compression.py      # contextual compression
│   │   │   ├── llm.py              # Anthropic/OpenAI/fallback wrapper
│   │   │   └── rag_pipeline.py     # orchestrates every stage + trace
│   │   └── api/                    # documents / query / techniques routes
│   ├── requirements.txt
│   ├── .env.example
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── components/              # Sidebar, TechniquePanel, ChatWindow,
│   │   │                             # MessageBubble, PipelineInspector
│   │   ├── App.jsx / App.css
│   │   └── api.js
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml
└── LEARNING_GUIDE.md
```

## API reference (once running)

Full interactive docs at `/docs` (Swagger) or `/redoc`. Key endpoints:

- `POST /api/documents/upload` — upload one or more files (multipart form, field `files`)
- `GET /api/documents` — list indexed documents
- `DELETE /api/documents/{doc_id}` — remove a document from the index
- `GET /api/techniques` — technique metadata (used by the UI's toggle panel)
- `POST /api/query` — ask a question, with a `technique_config` body controlling which techniques run
- `GET /api/health` — liveness + index size

## Notes & limitations

- FAISS `IndexFlatIP` is an exact-search index — great for learning and for
  knowledge bases up to a few hundred thousand chunks. For larger corpora,
  swap in an ANN index (`IndexHNSWFlat`, or a managed vector DB).
- Deleting a document rebuilds the FAISS index from remaining vectors (flat
  indexes don't support in-place delete). Fine at this scale.
- The LLM calls in `query_transform.py` and `compression.py` add latency and
  cost — that's expected; they're separate toggles so you can see the
  precision/latency trade-off directly in the UI.
