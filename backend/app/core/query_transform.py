"""
Query transformation techniques -- these all try to bridge the gap
between how a user phrases a question and how the answer is phrased in
the source documents.

1. Query expansion / rewriting: ask the LLM to rewrite the user's
   question into a clearer, more complete search query (fixes typos,
   spells out acronyms, adds implied context).

2. HyDE (Hypothetical Document Embeddings): ask the LLM to write a
   *hypothetical answer* to the question, then embed THAT instead of the
   raw question. Intuition: an answer-shaped piece of text is often
   closer in embedding space to the real answer passages than a
   question-shaped piece of text is. (Gao et al., 2022)

3. Multi-query retrieval: ask the LLM to generate several different
   phrasings / sub-questions for the same information need, retrieve for
   each, and merge results. This increases recall for ambiguous or
   multi-part questions.
"""
from typing import List
from app.core.llm import complete


def expand_query(question: str) -> str:
    system = (
        "You rewrite user questions into clear, self-contained search "
        "queries for a document retrieval system. Expand acronyms, fix "
        "ambiguity, keep it under 40 words. Reply with ONLY the rewritten "
        "query, nothing else."
    )
    result = complete(question, system=system)
    return result.strip() or question


def generate_hyde_document(question: str) -> str:
    system = (
        "Write a short, plausible-sounding passage (3-5 sentences) that "
        "would answer the following question, as if it came from an "
        "internal company document. It does not need to be factually "
        "verified -- it is used only to improve semantic search. Reply "
        "with ONLY the passage."
    )
    result = complete(question, system=system)
    return result.strip() or question


def generate_multi_queries(question: str, n: int = 3) -> List[str]:
    system = (
        f"Generate {n} different search-query rephrasings of the user's "
        "question below, each exploring a different angle or sub-aspect. "
        "Reply with ONLY the queries, one per line, no numbering."
    )
    result = complete(question, system=system)
    lines = [l.strip("-* \t") for l in result.splitlines() if l.strip()]
    queries = lines[:n] if lines else [question]
    if question not in queries:
        queries.append(question)
    return queries
