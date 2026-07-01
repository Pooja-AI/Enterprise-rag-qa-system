from fastapi import APIRouter

from app.core.rag_pipeline import run_pipeline
from app.models.schemas import QueryRequest, QueryResponse

router = APIRouter(prefix="/api/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query(request: QueryRequest):
    answer, sources, trace, generated_queries, hyde_document = run_pipeline(
        question=request.question,
        config=request.technique_config,
        doc_ids=request.doc_ids,
    )
    return QueryResponse(
        answer=answer,
        sources=sources,
        trace=trace,
        generated_queries=generated_queries,
        hyde_document=hyde_document,
    )
