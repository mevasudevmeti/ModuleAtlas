from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, UploadFile

from app.models.document import DocumentMetadata
from app.services.document_chunking import TokenChunkingConfig
from app.services.indexing import IndexReport, index_pdf
from app.services.knowledge_store import DocumentConflict

router = APIRouter(prefix="/api/v1", tags=["documents"])


@router.post("/documents")
def upload_document(
    file: UploadFile,
    module: Annotated[str | None, Form()] = None,
    week: Annotated[str | None, Form()] = None,
    title: Annotated[str | None, Form()] = None,
    document_type: Annotated[str | None, Form()] = None,
    chunk_size: Annotated[int, Form(ge=1, le=254)] = TokenChunkingConfig().chunk_size,
    overlap: Annotated[int, Form(ge=0)] = 0,
    replace: Annotated[bool, Form()] = False,
) -> IndexReport:
    filename = Path((file.filename or "").replace("\\", "/")).name
    if Path(filename).suffix.lower() != ".pdf" or "\x00" in filename or len(filename.encode()) > 255:
        raise HTTPException(422, "Provide a valid PDF filename")
    if overlap >= chunk_size:
        raise HTTPException(422, "Overlap must be smaller than chunk size")
    config = TokenChunkingConfig(chunk_size=chunk_size, overlap=overlap)
    metadata = DocumentMetadata(module=module, week=week, title=title, document_type=document_type)
    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / filename
            with path.open("wb") as output:
                copyfileobj(file.file, output)
            return index_pdf(path, metadata, config, replace=replace)
    except DocumentConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(503, "Indexing unavailable. Check local model and database setup.") from exc
