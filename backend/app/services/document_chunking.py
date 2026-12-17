import hashlib
import json
from collections.abc import Iterator
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.chunk import DocumentChunk
from app.models.document import IngestedDocument
from app.services.minilm import TOKENIZER_ID
from app.services.token_chunking import token_windows


class WindowConfig(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    chunk_size: int
    overlap: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class CharacterChunkingConfig(WindowConfig):
    chunk_size: int = Field(default=800, gt=0)


class TokenChunkingConfig(WindowConfig):
    # MiniLM's 256 positions include CLS and SEP.
    chunk_size: int = Field(default=128, gt=0, le=254)


def character_windows(
    text: str, size: int, overlap: int
) -> Iterator[tuple[int, int, None]]:
    for start in range(0, len(text), size - overlap):
        end = min(start + size, len(text))
        yield start, end, None
        if end == len(text):
            break


def chunk_document(
    document: IngestedDocument,
    config: CharacterChunkingConfig | TokenChunkingConfig = CharacterChunkingConfig(),
) -> list[DocumentChunk]:
    """Slice extracted page strings using zero-based, half-open offsets."""
    chunks = []
    use_tokens = isinstance(config, TokenChunkingConfig)
    strategy = "fixed-token-v1" if use_tokens else "fixed-character-v1"
    windows = token_windows if use_tokens else character_windows
    for page in document.pages:
        for start, end, count in windows(page.text, config.chunk_size, config.overlap):
            text = page.text[start:end]
            if not text.strip():
                continue
            identity = [
                strategy, config.chunk_size, config.overlap, document.document_id,
                page.page_number, start, end, text,
            ]
            if use_tokens:
                identity.append(TOKENIZER_ID)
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
                tokenizer_id=TOKENIZER_ID if use_tokens else None,
                token_count=count,
            ))
    return chunks
