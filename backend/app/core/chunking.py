"""
Chunking strategies.

TECHNIQUE NOTES (for learners):
---------------------------------
1. Recursive character chunking: split on a hierarchy of separators
   (paragraph -> sentence -> word) so chunks break at natural boundaries
   instead of mid-sentence. This is the workhorse "default" chunker used
   by most production RAG systems.

2. Parent-child ("small-to-big") chunking: build small chunks for precise
   embedding similarity search, but keep a pointer to a larger "parent"
   chunk that gets sent to the LLM. This gives you the best of both
   worlds: dense retrieval on short focused chunks (better recall,
   better ranking) plus enough surrounding context for the LLM to
   generate a good answer.
"""
import re
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

from app.config import settings


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    text: str
    parent_id: Optional[str] = None
    order: int = 0


@dataclass
class ParentChunk:
    parent_id: str
    doc_id: str
    filename: str
    text: str


def _split_recursive(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Recursively split text using a hierarchy of separators."""
    separators = ["\n\n", "\n", ". ", " "]

    def split(text: str, seps: List[str]) -> List[str]:
        if len(text) <= chunk_size:
            return [text] if text.strip() else []
        if not seps:
            # Hard split as last resort
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        sep = seps[0]
        parts = text.split(sep)
        chunks, current = [], ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > chunk_size:
                    chunks.extend(split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        return chunks

    raw_chunks = split(text, separators)

    # Apply overlap by prepending the tail of the previous chunk
    if overlap <= 0 or len(raw_chunks) < 2:
        return raw_chunks

    overlapped = [raw_chunks[0]]
    for i in range(1, len(raw_chunks)):
        prev_tail = raw_chunks[i - 1][-overlap:]
        overlapped.append(prev_tail + raw_chunks[i])
    return overlapped


def chunk_document(
    doc_id: str,
    filename: str,
    text: str,
    chunk_size: int = None,
    overlap: int = None,
) -> List[Chunk]:
    """Standard recursive chunking -> flat list of Chunk objects."""
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap = overlap or settings.CHUNK_OVERLAP

    text = re.sub(r"[ \t]+", " ", text).strip()
    pieces = _split_recursive(text, chunk_size, overlap)

    chunks = []
    for i, piece in enumerate(pieces):
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}-c{i}",
                doc_id=doc_id,
                filename=filename,
                text=piece.strip(),
                order=i,
            )
        )
    return chunks


def chunk_document_parent_child(
    doc_id: str, filename: str, text: str
) -> tuple[List[ParentChunk], List[Chunk]]:
    """
    Small-to-big chunking: build large 'parent' chunks first, then split
    each parent into smaller 'child' chunks used for embedding search.
    The child->parent mapping lets the retriever return the parent's
    fuller context once a child chunk is found relevant.
    """
    text = re.sub(r"[ \t]+", " ", text).strip()
    parent_texts = _split_recursive(text, settings.PARENT_CHUNK_SIZE, overlap=0)

    parents: List[ParentChunk] = []
    children: List[Chunk] = []

    for p_idx, parent_text in enumerate(parent_texts):
        parent_id = f"{doc_id}-p{p_idx}"
        parents.append(
            ParentChunk(parent_id=parent_id, doc_id=doc_id, filename=filename, text=parent_text.strip())
        )
        child_texts = _split_recursive(parent_text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        for c_idx, child_text in enumerate(child_texts):
            children.append(
                Chunk(
                    chunk_id=f"{parent_id}-c{c_idx}",
                    doc_id=doc_id,
                    filename=filename,
                    text=child_text.strip(),
                    parent_id=parent_id,
                    order=c_idx,
                )
            )

    return parents, children
