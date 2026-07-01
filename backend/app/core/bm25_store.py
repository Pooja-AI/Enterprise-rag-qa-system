"""
Sparse lexical retrieval using BM25 (via rank_bm25).

BM25 is a classic term-frequency ranking function. It excels at exact
keyword / acronym / product-code matches that dense embeddings can
sometimes miss (e.g. "SKU-4471", "CVE-2023-1234"). Combining it with
dense retrieval (see hybrid_retriever.py) typically beats either alone.

This store is rebuilt in memory from the vector store's metadata each
time the process starts or a document changes -- BM25 corpora are cheap
to rebuild and this keeps the two stores trivially in sync.
"""
import re
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Store:
    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.corpus_meta: List[Dict] = []

    def build(self, chunk_metadata: List[Dict]):
        self.corpus_meta = chunk_metadata
        tokenized = [_tokenize(m["text"]) for m in chunk_metadata]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, top_k: int, doc_ids: Optional[List[str]] = None) -> List[Dict]:
        if self.bm25 is None or not self.corpus_meta:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []
        for i in ranked:
            meta = self.corpus_meta[i]
            if doc_ids and meta["doc_id"] not in doc_ids:
                continue
            if scores[i] <= 0:
                continue
            results.append({**meta, "sparse_score": float(scores[i])})
            if len(results) >= top_k:
                break
        return results


bm25_store = BM25Store()
