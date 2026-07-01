"""
Cross-encoder re-ranking.

Bi-encoders (used for the initial dense retrieval) embed the query and
each document independently, which is fast but loses fine-grained
query-document interaction. A cross-encoder instead feeds the
(query, document) pair jointly through a transformer and outputs a
single relevance score -- much more accurate, but too slow to run over
an entire corpus. The standard pattern (used here) is:

    1. Cheap, fast retrieval (dense + sparse) narrows millions of
       documents down to ~10-20 candidates.
    2. Slow, accurate cross-encoder reranks just those candidates.

This is one of the highest-ROI additions to a RAG pipeline.
"""
from functools import lru_cache
from typing import List, Dict

from app.config import settings


@lru_cache(maxsize=1)
def _get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.RERANKER_MODEL)


def rerank(query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
    if not candidates:
        return []
    model = _get_reranker()
    pairs = [[query, c["text"]] for c in candidates]
    scores = model.predict(pairs)

    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]
