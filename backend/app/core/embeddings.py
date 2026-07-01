"""
Thin wrapper around a local sentence-transformers embedding model.

Kept in its own module (singleton pattern) so the (fairly slow) model
weights only get loaded into memory once per process, and so every part
of the pipeline that needs an embedding calls the same function.
"""
from functools import lru_cache
from typing import List
import numpy as np

from app.config import settings


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.EMBEDDING_MODEL)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a list of strings -> (n, dim) float32 numpy array, L2-normalized
    so a plain dot product is equivalent to cosine similarity."""
    if not texts:
        return np.zeros((0, 384), dtype="float32")
    model = _get_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.astype("float32")


def embed_query(query: str) -> np.ndarray:
    return embed_texts([query])[0]
