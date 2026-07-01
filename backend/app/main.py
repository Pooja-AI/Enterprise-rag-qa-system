from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api import routes_documents, routes_query, routes_techniques
from app.core.vector_store import vector_store
from app.core.bm25_store import bm25_store

app = FastAPI(
    title="Enterprise Knowledge Base Q&A",
    description="RAG-powered Q&A system over an internal knowledge base, with pluggable advanced retrieval techniques.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_documents.router)
app.include_router(routes_query.router)
app.include_router(routes_techniques.router)


@app.on_event("startup")
async def startup():
    # Rebuild the in-memory BM25 index from whatever was persisted to disk
    bm25_store.build(vector_store.all_chunk_texts())


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "documents_indexed": len(vector_store.list_documents()),
        "chunks_indexed": len(vector_store.metadata),
    }
