from pydantic import BaseModel

from app.models.document import DocumentMetadata


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    metadata: DocumentMetadata
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    text: str
    strategy: str
    chunk_size: int
    overlap: int
