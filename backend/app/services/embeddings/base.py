from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingProfile:
    model: str
    revision: str
    dimensions: int
    preprocessing: dict[str, str | int | bool]


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    model: str
    revision: str
    dimensions: int
    preprocessing: dict[str, str | int | bool]
    latency_ms: float


class EmbeddingService(ABC):
    profile: EmbeddingProfile
    def embed(self, text: str) -> EmbeddingResult:
        """Encode a single query or passage using the same pipeline as a batch."""
        return self.embed_batch([text])

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> EmbeddingResult:
        """Return one vector per input in the original order."""
