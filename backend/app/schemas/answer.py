from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.search import SearchRequest, SearchStrategy


class AnswerRequest(SearchRequest):
    strategy: SearchStrategy = "hybrid"
    max_claims: int = Field(default=1, ge=1, le=5, strict=True)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    statement: str = Field(min_length=1)
    source: int = Field(ge=1)
    quote: str = Field(min_length=1)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[Claim] = Field(max_length=5)


class EvidenceCheck(BaseModel):
    reason: str
    decision: Literal["accept", "reject"]


class Citation(BaseModel):
    number: int
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    start_char: int
    end_char: int
    excerpt: str


class AnswerResponse(BaseModel):
    status: Literal["answered", "insufficient_evidence", "unverified"]
    answer: str
    citations: list[Citation]
    strategy: SearchStrategy
    context_chunks: int
    retrieval_ms: float
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    generation_ms: int | None = None
    verification_ms: int | None = None
    elapsed_ms: float
