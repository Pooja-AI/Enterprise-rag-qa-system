"""Pydantic request/response models used across the API."""
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    num_parent_chunks: int
    status: str


class IngestResponse(BaseModel):
    documents: List[DocumentInfo]
    message: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    text: str
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    fused_score: Optional[float] = None
    rerank_score: Optional[float] = None
    stage: str = "final"  # which pipeline stage produced this result


class TechniqueConfig(BaseModel):
    """Toggle individual advanced RAG techniques on/off — this is what
    powers the 'learning mode' in the UI: users can flip switches and see
    exactly how each technique changes retrieval and the final answer."""
    use_hybrid_search: bool = True
    use_query_expansion: bool = False
    use_hyde: bool = False
    use_multi_query: bool = False
    use_reranking: bool = True
    use_contextual_compression: bool = False
    use_small_to_big: bool = False
    top_k: int = 5


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    technique_config: TechniqueConfig = TechniqueConfig()
    doc_ids: Optional[List[str]] = None  # restrict search to specific docs


class PipelineTrace(BaseModel):
    """Step-by-step record of what the pipeline did, for the learning UI."""
    step: str
    detail: str
    data: Optional[dict] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[RetrievedChunk]
    trace: List[PipelineTrace]
    generated_queries: Optional[List[str]] = None
    hyde_document: Optional[str] = None


class DeleteResponse(BaseModel):
    message: str
