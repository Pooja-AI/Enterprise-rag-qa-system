"""
Central configuration for the Enterprise Knowledge Base Q&A system.

All tunables for the RAG pipeline live here so learners can experiment
by changing a single file instead of hunting through the codebase.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "indexes"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    # ---- LLM provider -------------------------------------------------
    # Supported: "anthropic" | "openai" | "none" (extractive fallback,
    # no API key needed -- useful for learning the retrieval side only)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # ---- Embeddings -----------------------------------------------------
    # Local, free, runs on CPU. Downloaded from HuggingFace on first run,
    # so the machine running the backend needs internet access once.
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # ---- Chunking ---------------------------------------------------------
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    PARENT_CHUNK_SIZE: int = int(os.getenv("PARENT_CHUNK_SIZE", "3200"))  # for small-to-big retrieval

    # ---- Retrieval ----------------------------------------------------------
    TOP_K_DENSE: int = int(os.getenv("TOP_K_DENSE", "10"))
    TOP_K_SPARSE: int = int(os.getenv("TOP_K_SPARSE", "10"))
    TOP_K_FINAL: int = int(os.getenv("TOP_K_FINAL", "5"))
    RRF_K: int = int(os.getenv("RRF_K", "60"))  # reciprocal rank fusion constant

    # ---- CORS ----------------------------------------------------------------
    ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")


settings = Settings()
