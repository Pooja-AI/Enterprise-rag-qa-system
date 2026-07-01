"""
Dense vector store backed by FAISS (IndexFlatIP on normalized vectors,
i.e. cosine similarity). A single global index is used for the whole
knowledge base; metadata for each vector is kept in a parallel Python
list and persisted to disk alongside the FAISS index so the server can
restart without losing the knowledge base.
"""
import pickle
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import faiss

from app.config import settings
from app.core.chunking import Chunk, ParentChunk
from app.core.embeddings import embed_texts

INDEX_PATH = settings.INDEX_DIR / "faiss.index"
META_PATH = settings.INDEX_DIR / "meta.pkl"


class VectorStore:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        # parallel metadata: position i in self.index <-> self.metadata[i]
        self.metadata: List[Dict] = []
        self.parents: Dict[str, ParentChunk] = {}
        self._load()

    # ---------------------------------------------------------------- IO
    def _load(self):
        if INDEX_PATH.exists() and META_PATH.exists():
            self.index = faiss.read_index(str(INDEX_PATH))
            with open(META_PATH, "rb") as f:
                state = pickle.load(f)
                self.metadata = state["metadata"]
                self.parents = state.get("parents", {})
                self.dim = state.get("dim", self.dim)

    def _persist(self):
        faiss.write_index(self.index, str(INDEX_PATH))
        with open(META_PATH, "wb") as f:
            pickle.dump({"metadata": self.metadata, "parents": self.parents, "dim": self.dim}, f)

    # ------------------------------------------------------------ mutate
    def add_chunks(self, chunks: List[Chunk], parents: Optional[List[ParentChunk]] = None):
        if not chunks:
            return
        vectors = embed_texts([c.text for c in chunks])
        if self.index.ntotal == 0 and vectors.shape[1] != self.dim:
            self.dim = vectors.shape[1]
            self.index = faiss.IndexFlatIP(self.dim)

        self.index.add(vectors)
        for c in chunks:
            self.metadata.append(
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "text": c.text,
                    "parent_id": c.parent_id,
                }
            )
        if parents:
            for p in parents:
                self.parents[p.parent_id] = p
        self._persist()

    def delete_document(self, doc_id: str):
        """FAISS IndexFlatIP has no native delete, so we rebuild the index
        without the target document's vectors. Fine at this scale;
        production systems would use an ANN index that supports deletes."""
        keep_positions = [i for i, m in enumerate(self.metadata) if m["doc_id"] != doc_id]
        if len(keep_positions) == len(self.metadata):
            return  # nothing to delete

        if keep_positions:
            kept_vectors = np.vstack([self.index.reconstruct(i) for i in keep_positions])
        else:
            kept_vectors = np.zeros((0, self.dim), dtype="float32")

        new_index = faiss.IndexFlatIP(self.dim)
        if kept_vectors.shape[0] > 0:
            new_index.add(kept_vectors)

        self.metadata = [self.metadata[i] for i in keep_positions]
        self.parents = {pid: p for pid, p in self.parents.items() if p.doc_id != doc_id}
        self.index = new_index
        self._persist()

    # -------------------------------------------------------------- read
    def search(self, query_vector: np.ndarray, top_k: int, doc_ids: Optional[List[str]] = None):
        if self.index.ntotal == 0:
            return []
        # over-fetch when filtering by doc_ids since FAISS flat search has no native filter
        fetch_k = min(self.index.ntotal, top_k * 5 if doc_ids else top_k)
        scores, indices = self.index.search(query_vector.reshape(1, -1), fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]
            if doc_ids and meta["doc_id"] not in doc_ids:
                continue
            results.append({**meta, "dense_score": float(score)})
            if len(results) >= top_k:
                break
        return results

    def get_parent(self, parent_id: str) -> Optional[ParentChunk]:
        return self.parents.get(parent_id)

    def list_documents(self) -> Dict[str, Dict]:
        docs: Dict[str, Dict] = {}
        for m in self.metadata:
            d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "filename": m["filename"], "num_chunks": 0})
            d["num_chunks"] += 1
        for doc_id, count in _count_parents(self.parents).items():
            if doc_id in docs:
                docs[doc_id]["num_parent_chunks"] = count
        for d in docs.values():
            d.setdefault("num_parent_chunks", 0)
        return docs

    def all_chunk_texts(self, doc_ids: Optional[List[str]] = None) -> List[Dict]:
        if doc_ids is None:
            return list(self.metadata)
        return [m for m in self.metadata if m["doc_id"] in doc_ids]


def _count_parents(parents: Dict[str, ParentChunk]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for p in parents.values():
        counts[p.doc_id] = counts.get(p.doc_id, 0) + 1
    return counts


# Singleton instance shared across the app
vector_store = VectorStore()
