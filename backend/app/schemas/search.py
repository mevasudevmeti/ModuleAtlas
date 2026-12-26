from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.chunk import DocumentChunk

SearchStrategy = Literal["keyword", "vector", "hybrid"]


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    module: str | None = Field(default=None, min_length=1, pattern=r"^[^\x00]+$")
    week: str | None = Field(default=None, min_length=1, pattern=r"^[^\x00]+$")
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class SearchRequest(SearchFilters):
    query: str = Field(min_length=1, max_length=2000, pattern=r"^[^\x00]+$")
    strategy: SearchStrategy = "keyword"
    top_k: int = Field(default=5, ge=1, le=100, strict=True)


class RankedChunk(BaseModel):
    rank: int
    score: float
    chunk: DocumentChunk
    keyword_rank: int | None = None
    vector_rank: int | None = None


class SearchResponse(BaseModel):
    strategy: SearchStrategy
    top_k: int
    results: list[RankedChunk]
    latency_ms: float
    embedding_ms: float | None = None
    model: str | None = None
    revision: str | None = None
    candidate_limit: int
    rrf_constant: int | None = None
