import shutil
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import settings
from app.core.document_loader import load_document
from app.core.chunking import chunk_document, chunk_document_parent_child
from app.core.vector_store import vector_store
from app.core.bm25_store import bm25_store
from app.models.schemas import IngestResponse, DocumentInfo, DeleteResponse

router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def _rebuild_bm25():
    bm25_store.build(vector_store.all_chunk_texts())


@router.post("/upload", response_model=IngestResponse)
async def upload_documents(files: List[UploadFile] = File(...)):
    results = []
    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported file type: {suffix}")

        doc_id = str(uuid.uuid4())[:8]
        dest = settings.UPLOAD_DIR / f"{doc_id}_{file.filename}"
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            text = load_document(dest)
            if not text.strip():
                raise ValueError("No extractable text found in file.")

            # Build both a flat chunk set (used for hybrid/dense search)
            # AND parent/child chunks (used when small-to-big is enabled).
            parents, child_chunks = chunk_document_parent_child(doc_id, file.filename, text)
            flat_chunks = chunk_document(doc_id, file.filename, text)

            # We store the parent/child chunks as the searchable set since
            # they're a superset of granularity; flat chunking is kept
            # available for pipelines that want plain (non parent-child) chunks.
            vector_store.add_chunks(child_chunks, parents=parents)
            _rebuild_bm25()

            results.append(DocumentInfo(
                doc_id=doc_id,
                filename=file.filename,
                num_chunks=len(child_chunks),
                num_parent_chunks=len(parents),
                status="indexed",
            ))
        except Exception as exc:  # noqa: BLE001
            results.append(DocumentInfo(
                doc_id=doc_id, filename=file.filename, num_chunks=0, num_parent_chunks=0,
                status=f"failed: {exc}",
            ))

    return IngestResponse(documents=results, message=f"Processed {len(files)} file(s).")


@router.get("", response_model=List[DocumentInfo])
async def list_documents():
    docs = vector_store.list_documents()
    return [
        DocumentInfo(
            doc_id=d["doc_id"],
            filename=d["filename"],
            num_chunks=d["num_chunks"],
            num_parent_chunks=d.get("num_parent_chunks", 0),
            status="indexed",
        )
        for d in docs.values()
    ]


@router.delete("/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str):
    vector_store.delete_document(doc_id)
    _rebuild_bm25()
    return DeleteResponse(message=f"Deleted document {doc_id}")
