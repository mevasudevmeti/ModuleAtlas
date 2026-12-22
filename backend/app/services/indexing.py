from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

import psycopg
import pymupdf
from pydantic import BaseModel

from app.models.document import DocumentMetadata
from app.services.document_chunking import TokenChunkingConfig, chunk_document
from app.services.document_ingestion import DocumentIngestionService
from app.services.embeddings.factory import create_embedding_service
from app.services.knowledge_store import KnowledgeStore

# PyMuPDF must not process documents simultaneously in multiple request threads.
_pdf_lock = Lock()


class IndexReport(BaseModel):
    status: Literal["inserted", "duplicate", "replaced"]
    document_id: str
    filename: str
    pages: int
    pages_with_chunks: int
    chunks: int
    embeddings_generated: int
    model: str
    revision: str
    dimensions: int
    config: TokenChunkingConfig
    embedding_ms: float
    elapsed_ms: float


def index_pdf(
    path: Path,
    metadata: DocumentMetadata,
    config: TokenChunkingConfig,
    *,
    replace: bool = False,
) -> IndexReport:
    start = perf_counter()
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError("Provide an existing PDF file")
    if any("\x00" in value for value in metadata.model_dump().values() if value):
        raise ValueError("Metadata cannot contain null characters")
    try:
        with _pdf_lock:
            with path.open("rb") as stream:
                if b"%PDF-" not in stream.read(1024):
                    raise ValueError("Invalid PDF header")
            document = DocumentIngestionService().ingest_pdf(path, metadata)
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise ValueError("Cannot read PDF. Check for corruption or password protection.") from exc

    try:
        chunks = chunk_document(document, config)
        if not chunks:
            raise ValueError("PDF has no encodable native text")
        store = KnowledgeStore()
        encoder = create_embedding_service()
        profile = encoder.profile
        generated = 0
        embedding_ms = 0.0
        if not replace and store.is_duplicate(document, chunks, profile):
            status = "duplicate"
        else:
            batch = encoder.embed_batch([chunk.text for chunk in chunks])
            generated = len(batch.vectors)
            embedding_ms = batch.latency_ms
            status = store.save(document, chunks, batch, replace=replace)
    except psycopg.Error as exc:
        raise RuntimeError("Database operation failed. Check PostgreSQL and migrations.") from exc

    return IndexReport(
        status=status,
        document_id=document.document_id,
        filename=document.filename,
        pages=document.page_count,
        pages_with_chunks=len({chunk.page_number for chunk in chunks}),
        chunks=len(chunks),
        embeddings_generated=generated,
        model=profile.model,
        revision=profile.revision,
        dimensions=profile.dimensions,
        config=config,
        embedding_ms=round(embedding_ms, 2),
        elapsed_ms=round((perf_counter() - start) * 1000, 2),
    )
