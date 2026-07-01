"""Static metadata describing each RAG technique, served to the frontend
so the 'Learn' panel can explain each toggle without duplicating text
between backend and frontend."""
from fastapi import APIRouter

router = APIRouter(prefix="/api/techniques", tags=["techniques"])

TECHNIQUES = [
    {
        "key": "use_hybrid_search",
        "name": "Hybrid Search (Dense + BM25)",
        "summary": "Combines semantic vector search with keyword-based BM25 search using Reciprocal Rank Fusion, catching both conceptual matches and exact keyword/code matches.",
        "default": True,
    },
    {
        "key": "use_query_expansion",
        "name": "Query Expansion",
        "summary": "Uses the LLM to rewrite a vague or ambiguous question into a clearer, more complete search query before retrieval.",
        "default": False,
    },
    {
        "key": "use_hyde",
        "name": "HyDE (Hypothetical Document Embeddings)",
        "summary": "Generates a hypothetical answer to the question and embeds that instead of the raw question, often landing closer to real answer passages in embedding space.",
        "default": False,
    },
    {
        "key": "use_multi_query",
        "name": "Multi-Query Retrieval",
        "summary": "Generates several rephrasings of the question, retrieves for each, and merges results -- improves recall on multi-part or ambiguous questions.",
        "default": False,
    },
    {
        "key": "use_reranking",
        "name": "Cross-Encoder Reranking",
        "summary": "Re-scores the top candidates with a slower but far more accurate cross-encoder model that jointly reads the query and each passage.",
        "default": True,
    },
    {
        "key": "use_contextual_compression",
        "name": "Contextual Compression",
        "summary": "Uses the LLM to strip each retrieved chunk down to only the sentences relevant to the question before generation.",
        "default": False,
    },
    {
        "key": "use_small_to_big",
        "name": "Small-to-Big Retrieval",
        "summary": "Searches over small precise child chunks but hands the LLM the larger parent chunk they belong to, balancing retrieval precision with generation context.",
        "default": False,
    },
]


@router.get("")
async def list_techniques():
    return TECHNIQUES
