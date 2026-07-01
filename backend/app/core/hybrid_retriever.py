"""
Hybrid retrieval: fuse dense (FAISS) and sparse (BM25) result lists using
Reciprocal Rank Fusion (RRF).

WHY RRF instead of averaging raw scores?
Dense cosine-similarity scores and BM25 scores live on completely
different scales, so naively averaging them is meaningless. RRF instead
only looks at each result's *rank* in each list:

    RRF_score(doc) = sum over each ranking r that contains doc of  1 / (k + rank_r(doc))

This is scale-free, simple, and works surprisingly well in practice --
it's the same technique used by Elasticsearch's hybrid search feature.
"""
from typing import List, Dict, Optional

from app.config import settings
from app.core.vector_store import vector_store
from app.core.bm25_store import bm25_store
from app.core.embeddings import embed_query


def reciprocal_rank_fusion(ranked_lists: List[List[Dict]], k: int = None) -> List[Dict]:
    k = k or settings.RRF_K
    fused: Dict[str, Dict] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            cid = item["chunk_id"]
            if cid not in fused:
                fused[cid] = {**item, "fused_score": 0.0}
            fused[cid]["fused_score"] += 1.0 / (k + rank + 1)
            # carry through original scores for display/debugging
            if "dense_score" in item:
                fused[cid]["dense_score"] = item["dense_score"]
            if "sparse_score" in item:
                fused[cid]["sparse_score"] = item["sparse_score"]

    return sorted(fused.values(), key=lambda x: x["fused_score"], reverse=True)


def dense_search(query: str, top_k: int, doc_ids: Optional[List[str]] = None) -> List[Dict]:
    qvec = embed_query(query)
    return vector_store.search(qvec, top_k, doc_ids)


def sparse_search(query: str, top_k: int, doc_ids: Optional[List[str]] = None) -> List[Dict]:
    return bm25_store.search(query, top_k, doc_ids)


def hybrid_search(
    query: str,
    top_k_dense: int = None,
    top_k_sparse: int = None,
    doc_ids: Optional[List[str]] = None,
) -> List[Dict]:
    top_k_dense = top_k_dense or settings.TOP_K_DENSE
    top_k_sparse = top_k_sparse or settings.TOP_K_SPARSE

    dense_results = dense_search(query, top_k_dense, doc_ids)
    sparse_results = sparse_search(query, top_k_sparse, doc_ids)
    return reciprocal_rank_fusion([dense_results, sparse_results])
