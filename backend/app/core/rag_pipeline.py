"""
Orchestrates the full RAG pipeline, wiring together every technique
based on the TechniqueConfig the user selects in the UI. Every stage
appends a human-readable trace entry so the frontend "learning mode"
can show exactly what happened, step by step.
"""
from typing import List, Dict, Optional

from app.config import settings
from app.core.vector_store import vector_store
from app.core.hybrid_retriever import hybrid_search, dense_search
from app.core.reranker import rerank
from app.core.query_transform import expand_query, generate_hyde_document, generate_multi_queries
from app.core.compression import compress_chunks
from app.core.embeddings import embed_query
from app.core.llm import complete
from app.models.schemas import TechniqueConfig, PipelineTrace, RetrievedChunk


ANSWER_SYSTEM_PROMPT = """You are an enterprise knowledge-base assistant.
Answer the user's question using ONLY the provided context passages.
If the answer is not contained in the context, say you don't have
enough information -- do not make anything up. Cite sources inline
using [1], [2], etc. matching the passage numbers given."""


def _build_context_block(chunks: List[Dict]) -> str:
    lines = []
    for i, c in enumerate(chunks):
        lines.append(f"[{i + 1}] (source: {c['filename']})\n{c['text']}")
    return "\n\n".join(lines)


def run_pipeline(question: str, config: TechniqueConfig, doc_ids: Optional[List[str]] = None):
    trace: List[PipelineTrace] = []
    generated_queries = None
    hyde_document = None

    # ---- Stage 1: Query transformation --------------------------------
    search_query = question
    if config.use_query_expansion:
        search_query = expand_query(question)
        trace.append(PipelineTrace(
            step="Query Expansion",
            detail="Rewrote the raw question into a clearer search query.",
            data={"original": question, "expanded": search_query},
        ))

    if config.use_hyde:
        hyde_document = generate_hyde_document(question)
        trace.append(PipelineTrace(
            step="HyDE",
            detail="Generated a hypothetical answer passage; will embed this instead of the raw question.",
            data={"hyde_document": hyde_document},
        ))

    # ---- Stage 2: Retrieval ---------------------------------------------
    queries_to_run = [search_query]
    if config.use_multi_query:
        generated_queries = generate_multi_queries(question)
        queries_to_run = generated_queries
        trace.append(PipelineTrace(
            step="Multi-Query Generation",
            detail=f"Generated {len(generated_queries)} query variations to broaden recall.",
            data={"queries": generated_queries},
        ))

    all_candidates: Dict[str, Dict] = {}
    for q in queries_to_run:
        # HyDE overrides the embedding text (not the BM25 lexical text)
        embed_text = hyde_document if config.use_hyde else q

        if config.use_hybrid_search:
            qvec = embed_query(embed_text)
            dense_results = vector_store.search(qvec, settings.TOP_K_DENSE, doc_ids)
            from app.core.hybrid_retriever import sparse_search, reciprocal_rank_fusion
            sparse_results = sparse_search(q, settings.TOP_K_SPARSE, doc_ids)
            fused = reciprocal_rank_fusion([dense_results, sparse_results])
        else:
            qvec = embed_query(embed_text)
            fused = vector_store.search(qvec, settings.TOP_K_DENSE, doc_ids)
            for r in fused:
                r["fused_score"] = r.get("dense_score", 0.0)

        for r in fused:
            cid = r["chunk_id"]
            if cid not in all_candidates or r.get("fused_score", 0) > all_candidates[cid].get("fused_score", 0):
                all_candidates[cid] = r

    candidates = sorted(all_candidates.values(), key=lambda x: x.get("fused_score", 0), reverse=True)
    candidates = candidates[: max(settings.TOP_K_DENSE, settings.TOP_K_SPARSE)]

    trace.append(PipelineTrace(
        step="Retrieval (Hybrid)" if config.use_hybrid_search else "Retrieval (Dense only)",
        detail=f"Retrieved {len(candidates)} candidate chunks across {len(queries_to_run)} quer{'y' if len(queries_to_run)==1 else 'ies'}.",
        data={"num_candidates": len(candidates)},
    ))

    # ---- Stage 3: Small-to-big expansion --------------------------------
    if config.use_small_to_big:
        expanded = []
        seen_parents = set()
        for c in candidates:
            parent_id = c.get("parent_id")
            if parent_id and parent_id not in seen_parents:
                parent = vector_store.get_parent(parent_id)
                if parent:
                    expanded.append({**c, "text": parent.text})
                    seen_parents.add(parent_id)
                    continue
            expanded.append(c)
        candidates = expanded
        trace.append(PipelineTrace(
            step="Small-to-Big Expansion",
            detail="Swapped small matched chunks for their larger parent chunks to give the LLM more context.",
        ))

    # ---- Stage 4: Reranking ----------------------------------------------
    if config.use_reranking and candidates:
        candidates = rerank(question, candidates, top_k=config.top_k)
        trace.append(PipelineTrace(
            step="Cross-Encoder Reranking",
            detail=f"Re-scored candidates with a cross-encoder and kept the top {len(candidates)}.",
        ))
    else:
        candidates = candidates[: config.top_k]

    # ---- Stage 5: Contextual compression -----------------------------------
    if config.use_contextual_compression and candidates:
        candidates = compress_chunks(question, candidates)
        trace.append(PipelineTrace(
            step="Contextual Compression",
            detail="Trimmed each chunk down to only the sentences relevant to the question.",
        ))

    # ---- Stage 6: Generation ------------------------------------------------
    if not candidates:
        answer = "I couldn't find any relevant information in the knowledge base to answer this question."
        trace.append(PipelineTrace(step="Generation", detail="No candidates retrieved; skipped LLM call."))
    else:
        context_block = _build_context_block(candidates)
        prompt = f"Context passages:\n\n{context_block}\n\nQuestion: {question}\n\nAnswer:"
        answer = complete(prompt, system=ANSWER_SYSTEM_PROMPT)
        trace.append(PipelineTrace(
            step="Generation",
            detail=f"Sent {len(candidates)} passages to the LLM and generated a cited answer.",
        ))

    sources = [
        RetrievedChunk(
            chunk_id=c["chunk_id"],
            doc_id=c["doc_id"],
            filename=c["filename"],
            text=c["text"],
            dense_score=c.get("dense_score"),
            sparse_score=c.get("sparse_score"),
            fused_score=c.get("fused_score"),
            rerank_score=c.get("rerank_score"),
        )
        for c in candidates
    ]

    return answer, sources, trace, generated_queries, hyde_document
