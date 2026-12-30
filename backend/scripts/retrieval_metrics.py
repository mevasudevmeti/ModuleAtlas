from math import log2
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Page = tuple[str, int]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Source(Record):
    filename: Text = Field(pattern=r"^[^/\\]+\.[pP][dD][fF]$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    module: Text


class Evidence(Record):
    document: Text
    page: int = Field(gt=0)
    support: Text
    grade: int = Field(default=1, ge=1, le=3)


class Question(Record):
    id: Text
    module: Text
    category: Literal["factual", "conceptual", "comparison", "diagram", "cross-document", "unanswerable"]
    difficulty: Literal["easy", "medium", "hard"]
    question: Text
    evidence: list[Evidence]

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        if (self.category == "unanswerable") != (not self.evidence):
            raise ValueError("Only unanswerable questions have empty evidence")
        if len({(e.document, e.page) for e in self.evidence}) != len(self.evidence):
            raise ValueError("Repeated evidence page")
        if self.category == "cross-document" and len({e.document for e in self.evidence}) < 2:
            raise ValueError("Cross-document questions require multiple documents")
        return self


class Dataset(Record):
    split: Literal["development", "holdout"]
    review_status: Literal["provisional", "reviewed"]
    origin: Text
    documents: list[Source] = Field(min_length=1)
    questions: list[Question] = Field(min_length=1)

    @model_validator(mode="after")
    def check_sources(self) -> Self:
        filenames = {d.filename for d in self.documents}
        if len(filenames) != len(self.documents) or len({d.sha256 for d in self.documents}) != len(self.documents):
            raise ValueError("Duplicate filename or fingerprint")
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("Duplicate question ID")
        for question in self.questions:
            if any(e.document not in filenames for e in question.evidence):
                raise ValueError(f"Unknown source in {question.id}")
        return self


def score_pages(relevant: dict[Page, int], ranked: list[Page], k: int) -> dict[str, float]:
    """Keep chunk ranks, giving credit only to the first hit on each relevant page."""
    if k < 1:
        raise ValueError("K must be positive")
    if not relevant:
        return {"empty_result_rate": float(not ranked)}
    seen = set()
    dcg = 0.0
    reciprocal_rank = 0.0
    for rank, page in enumerate(ranked[:k], 1):
        if page not in relevant or page in seen:
            continue
        seen.add(page)
        if not reciprocal_rank:
            reciprocal_rank = 1 / rank
        dcg += (2 ** relevant[page] - 1) / log2(rank + 1)
    ideal = sum(
        (2 ** grade - 1) / log2(rank + 1)
        for rank, grade in enumerate(sorted(relevant.values(), reverse=True)[:k], 1)
    )
    return {
        "recall": len(seen) / len(relevant),
        "precision": len(seen) / k,
        "hit_rate": float(bool(seen)),
        "mrr": reciprocal_rank,
        "ndcg": dcg / ideal,
    }
