"""
Contextual compression.

Retrieved chunks are often only partially relevant -- a 500-token chunk
might contain one relevant sentence surrounded by noise. Contextual
compression uses a lightweight LLM pass to extract just the
sentence(s)/passage relevant to the query from each chunk, shrinking the
final context sent to the generator, which improves answer quality and
reduces cost/latency.
"""
from typing import List, Dict
from app.core.llm import complete


def compress_chunk(question: str, chunk_text: str) -> str:
    system = (
        "Extract ONLY the sentences from the passage below that are "
        "relevant to answering the question. Keep original wording. If "
        "nothing is relevant, reply with 'NOT RELEVANT'. Do not add "
        "commentary."
    )
    prompt = f"Question: {question}\n\nPassage:\n{chunk_text}"
    result = complete(prompt, system=system).strip()
    return result


def compress_chunks(question: str, chunks: List[Dict]) -> List[Dict]:
    compressed = []
    for c in chunks:
        extracted = compress_chunk(question, c["text"])
        if "NOT RELEVANT" in extracted.upper():
            continue
        new_chunk = dict(c)
        new_chunk["text"] = extracted or c["text"]
        compressed.append(new_chunk)
    return compressed or chunks  # never return empty context
