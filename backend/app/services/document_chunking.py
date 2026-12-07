import hashlib
import json
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.chunk import DocumentChunk
from app.models.document import IngestedDocument


class CharacterChunkingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    chunk_size: int = Field(default=800, gt=0)
    overlap: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


def chunk_document(
    document: IngestedDocument,
    config: CharacterChunkingConfig = CharacterChunkingConfig(),
) -> list[DocumentChunk]:
    """Slice extracted page strings using zero-based, half-open offsets."""
    chunks = []
    strategy = "fixed-character-v1"
    for page in document.pages:
        for start in range(0, len(page.text), config.chunk_size - config.overlap):
            end = min(start + config.chunk_size, len(page.text))
            text = page.text[start:end]
            if text.strip():
                identity = [
                    strategy, config.chunk_size, config.overlap, document.document_id,
                    page.page_number, start, end, text,
                ]
                chunk_id = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    filename=document.filename,
                    metadata=document.metadata.model_copy(),
                    page_number=page.page_number,
                    chunk_index=len(chunks),
                    start_char=start,
                    end_char=end,
                    text=text,
                    strategy=strategy,
                    chunk_size=config.chunk_size,
                    overlap=config.overlap,
                ))
            if end == len(page.text):
                break
    return chunks
